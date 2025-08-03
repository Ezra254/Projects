import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
import joblib
import os
import time
import sys
import glob
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from flagging import flag_dos_traffic  # Import the flagging module

# Ensure output is unbuffered for immediate printing
sys.stdout.reconfigure(line_buffering=True)

# Step 1: Parse the raw packet data from multiple CSV files
def parse_packet_data_from_multiple_csvs(csv_files):
    """
    Parse packet data from multiple CSV files into a single list of packet dictionaries.
    
    Args:
        csv_files (list): List of paths to CSV files.
    
    Returns:
        list: Combined list of packet dictionaries.
    """
    all_packets = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            packets = df.to_dict('records')
            print(f"Parsed {len(packets)} packets from CSV file: {csv_file}", flush=True)
            all_packets.extend(packets)
        except Exception as e:
            print(f"Error parsing packet data from {csv_file}: {str(e)}", flush=True)
    print(f"Total packets parsed from all CSV files: {len(all_packets)}", flush=True)
    return all_packets

# Step 2: Extract derived features from packets
def extract_features_from_packets(packets, time_window):
    """
    Extract features from packets by aggregating them into time windows.
    
    Args:
        packets (list): List of packet dictionaries.
        time_window (float): Size of the time window in seconds.
    
    Returns:
        list: List of feature dictionaries for each time window.
    """
    if not packets:
        print("No packets provided for feature extraction.", flush=True)
        return []

    # Sort packets by time
    packets = sorted(packets, key=lambda x: x['time'])
    features = []
    window_start = packets[0]['time']
    window_packets = []
    
    for packet in packets:
        packet_time = packet['time']
        
        if packet_time < window_start + time_window:
            window_packets.append(packet)
        else:
            if window_packets:
                features.append(compute_window_features(window_packets, window_start, time_window))
            window_start = packet_time
            window_packets = [packet]
    
    if window_packets:
        features.append(compute_window_features(window_packets, window_start, time_window))
    
    print(f"Extracted {len(features)} time windows with time_window={time_window} seconds.", flush=True)
    return features

def compute_window_features(window_packets, window_start, time_window):
    """
    Compute features for a single time window.
    
    Args:
        window_packets (list): List of packets in the window.
        window_start (float): Start time of the window.
        time_window (float): Size of the time window in seconds.
    
    Returns:
        dict: Dictionary of features for the window.
    """
    # Compute packet flow rate
    packet_count = len(window_packets)
    window_duration = min(time_window, window_packets[-1]['time'] - window_start)
    packet_flow_rate = packet_count / window_duration if window_duration > 0 else 0
    
    # Compute packet size statistics
    packet_sizes = [p['packet length'] for p in window_packets]
    mean_packet_size = np.mean(packet_sizes) if packet_sizes else 0
    std_packet_size = np.std(packet_sizes) if packet_sizes else 0
    max_packet_size = max(packet_sizes) if packet_sizes else 0
    
    # Compute inter-packet arrival times (IPAT)
    timestamps = [p['time'] for p in window_packets]
    ipat = np.diff(timestamps) if len(timestamps) > 1 else [0]
    mean_ipat = np.mean(ipat) if len(ipat) > 0 else float('inf')
    std_ipat = np.std(ipat) if len(ipat) > 0 else 0
    
    # Compute z-score of IPAT (simplified)
    global_mean_ipat = 0.25
    global_std_ipat = 0.05
    z_score_ipat = (mean_ipat - global_mean_ipat) / global_std_ipat if global_std_ipat > 0 else 0
    
    # Compute source IP statistics
    source_ips = [p['source IP'] for p in window_packets]
    unique_source_ips = len(set(source_ips))
    packet_count_per_ip = packet_count / unique_source_ips if unique_source_ips > 0 else 0
    
    # Compute source IP entropy
    ip_counts = pd.Series(source_ips).value_counts()
    ip_probs = ip_counts / ip_counts.sum()
    source_ip_entropy = -np.sum(ip_probs * np.log2(ip_probs)) if not ip_probs.empty else 0
    
    # Compute SYN-to-ACK ratio
    syn_count = sum(1 for p in window_packets if p['information'] == 'TCP SYN')
    ack_count = sum(1 for p in window_packets if 'TCP' in p['information'] and 'SYN' not in p['information'])
    syn_to_ack_ratio = syn_count / ack_count if ack_count > 0 else 0
    
    # Compute HTTP request rate
    http_requests = sum(1 for p in window_packets if p['information'] == 'HTTP')
    http_request_rate = http_requests / window_duration if window_duration > 0 else 0
    
    # Determine the window's label (majority voting)
    labels = [p['label'] for p in window_packets]
    label = 1 if sum(labels) > len(labels) / 2 else 0
    
    return {
        'packet_flow_rate': packet_flow_rate,
        'mean_packet_size': mean_packet_size,
        'std_packet_size': std_packet_size,
        'mean_ipat': mean_ipat,
        'std_ipat': std_ipat,
        'z_score_ipat': z_score_ipat,
        'unique_source_ips': unique_source_ips,
        'packet_count_per_ip': packet_count_per_ip,
        'max_packet_size': max_packet_size,
        'syn_to_ack_ratio': syn_to_ack_ratio,
        'http_request_rate': http_request_rate,
        'source_ip_entropy': source_ip_entropy,
        'label': label
    }

# Step 3: Train the Random Forest model with hyperparameter tuning
def train_model(features, network_type, protocol_priority="tcp"):
    """
    Train a Random Forest model on the extracted features with hyperparameter tuning.
    
    Args:
        features (list): List of feature dictionaries.
        network_type (str): Type of network ("home", "enterprise", "cloud").
        protocol_priority (str): Prioritized protocol ("tcp", "udp", "icmp").
    
    Returns:
        tuple: (model, X_train, X_test, y_train, y_test, val_predictions, val_reasons)
    """
    if not features:
        print("No features available for training.", flush=True)
        return None, None, None, None, None, [], []

    # Convert features to a DataFrame
    df = pd.DataFrame(features)
    X = df[['packet_flow_rate', 'mean_packet_size', 'std_packet_size',
            'mean_ipat', 'std_ipat', 'z_score_ipat', 'unique_source_ips',
            'packet_count_per_ip', 'max_packet_size', 'syn_to_ack_ratio',
            'http_request_rate', 'source_ip_entropy']]
    y = df['label']
    
    print(f"Number of samples (time windows) for training: {len(X)}", flush=True)
    
    if len(X) < 2:
        print("Dataset is too small (less than 2 samples). Skipping training.", flush=True)
        return None, None, None, None, None, [], []

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}", flush=True)

    n_splits = min(5, len(X_train))
    if n_splits < 2:
        print("Training set is too small for cross-validation. Training a simple Random Forest model without GridSearchCV.", flush=True)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
    else:
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=n_splits, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        
        print("Model Evaluation (with GridSearchCV):", flush=True)
        print(f"Best Parameters: {grid_search.best_params_}", flush=True)
    
    # Use the flagging logic to evaluate the model on the test set
    test_features = df.iloc[X_test.index].to_dict('records')
    val_predictions, val_reasons = flag_dos_traffic(model, test_features, threshold=0.5, network_type=network_type, protocol_priority=protocol_priority)
    
    print("Model Evaluation (with combined flagging logic):", flush=True)
    print(f"Accuracy: {accuracy_score(y_test, val_predictions):.2f}", flush=True)
    print(f"Precision: {precision_score(y_test, val_predictions, zero_division=0):.2f}", flush=True)
    print(f"Recall: {recall_score(y_test, val_predictions, zero_division=0):.2f}", flush=True)
    print(f"F1-Score: {f1_score(y_test, val_predictions, zero_division=0):.2f}", flush=True)
    
    feature_names = X.columns
    importances = model.feature_importances_
    print("\nFeature Importance:", flush=True)
    for feature, importance in zip(feature_names, importances):
        print(f"{feature}: {importance:.4f}", flush=True)
    
    print("\nSample Flagging Reasons (first 5 test windows):", flush=True)
    for i, (pred, reason) in enumerate(zip(val_predictions[:5], val_reasons[:5])):
        true_label = y_test.iloc[i]
        print(f"Window {i+1}: True Label = {true_label}, Prediction = {pred}, Reason = {reason}", flush=True)
    
    return model, X_train, X_test, y_train, y_test, val_predictions, val_reasons

# Step 4: Process all CSV files and train a single model
def process_all_csv_files(watch_dir, time_window=5, model_file="dos_model.joblib", network_type="enterprise", protocol_priority="tcp"):
    """
    Load all CSV files from the watch directory, extract features, train a single model, and save it.
    
    Args:
        watch_dir (str): Directory containing the CSV files.
        time_window (float): Size of the time window in seconds.
        model_file (str): Path to save the trained model.
        network_type (str): Type of network ("home", "enterprise", "cloud").
        protocol_priority (str): Prioritized protocol ("tcp", "udp", "icmp").
    
    Returns:
        bool: True if successful, False otherwise.
    """
    # Collect all protocol-specific CSV files
    csv_patterns = [
        os.path.join(watch_dir, "packet_data_tcp_*.csv"),
        os.path.join(watch_dir, "packet_data_udp_*.csv"),
        os.path.join(watch_dir, "packet_data_icmp_*.csv"),
        os.path.join(watch_dir, "packet_data_all_*.csv")
    ]
    
    csv_files = []
    for pattern in csv_patterns:
        matching_files = glob.glob(pattern)
        csv_files.extend(matching_files)
    
    if not csv_files:
        print("No CSV files found in the watch directory.", flush=True)
        return False
    
    print(f"Found {len(csv_files)} CSV files: {csv_files}", flush=True)
    
    # Parse packets from all CSV files
    print("Loading packets from all CSV files...", flush=True)
    packets = parse_packet_data_from_multiple_csvs(csv_files)
    if not packets:
        print("No packets parsed from the CSV files.", flush=True)
        return False
    
    print("Extracting features...", flush=True)
    features = extract_features_from_packets(packets, time_window)
    if not features:
        print("No features extracted.", flush=True)
        return False
    
    print("Training the model...", flush=True)
    model, X_train, X_test, y_train, y_test, val_predictions, val_reasons = train_model(features, network_type, protocol_priority)
    if model is None:
        print("Model training failed.", flush=True)
        return False
    
    print(f"Saving the model to {model_file}", flush=True)
    try:
        joblib.dump(model, model_file)
        print("Training complete!", flush=True)
        return True
    except Exception as e:
        print(f"Error saving the model: {str(e)}", flush=True)
        return False

# Step 5: File system event handler to monitor new CSV files
class CSVFileHandler(FileSystemEventHandler):
    def __init__(self, watch_dir, time_window, model_file, network_type, protocol_priority="tcp"):
        """
        Initialize the file handler.
        
        Args:
            watch_dir (str): Directory to monitor for new CSV files.
            time_window (float): Size of the time window in seconds.
            model_file (str): Path to save the trained model.
            network_type (str): Type of network ("home", "enterprise", "cloud").
            protocol_priority (str): Prioritized protocol ("tcp", "udp", "icmp").
        """
        self.watch_dir = watch_dir
        self.time_window = time_window
        self.model_file = model_file
        self.network_type = network_type
        self.protocol_priority = protocol_priority
        self.processed_files = set()  # Track processed files to avoid reprocessing

    def on_created(self, event):
        """
        Called when a file or directory is created.
        
        Args:
            event: Event object representing the file system event.
        """
        if event.is_directory:
            return
        if event.src_path.endswith('.csv') and event.src_path not in self.processed_files:
            print(f"New CSV file detected: {event.src_path}", flush=True)
            self.processed_files.add(event.src_path)
            time.sleep(1)  # Wait to ensure file is fully written
            success = process_all_csv_files(self.watch_dir, self.time_window, self.model_file, self.network_type, self.protocol_priority)
            if success:
                print(f"Successfully trained model using all CSV files and saved to {self.model_file}", flush=True)
            else:
                print(f"Failed to train model using all CSV files", flush=True)

# Main function to monitor the directory and process new CSV files
def monitor_directory(watch_dir, time_window=5, model_file="dos_model.joblib", network_type="enterprise", protocol_priority="tcp"):
    """
    Monitor a directory for new CSV files and train a model when a new file is detected.
    
    Args:
        watch_dir (str): Directory to monitor for new CSV files.
        time_window (float): Size of the time window in seconds.
        model_file (str): Path to save the trained model.
        network_type (str): Type of network ("home", "enterprise", "cloud").
        protocol_priority (str): Prioritized protocol ("tcp", "udp", "icmp").
    """
    print(f"Checking watch directory: {watch_dir}", flush=True)
    try:
        if not os.path.exists(watch_dir):
            print(f"Watch directory {watch_dir} does not exist. Creating it...", flush=True)
            os.makedirs(watch_dir)
            print(f"Successfully created directory: {watch_dir}", flush=True)
        else:
            print(f"Directory already exists: {watch_dir}", flush=True)
    except Exception as e:
        print(f"Error creating watch directory {watch_dir}: {str(e)}", flush=True)
        sys.exit(1)

    print(f"Looking for existing CSV files in {watch_dir}...", flush=True)
    success = process_all_csv_files(watch_dir, time_window, model_file, network_type, protocol_priority)
    if success:
        print(f"Successfully trained model using existing CSV files", flush=True)
    else:
        print(f"Failed to train model using existing CSV files", flush=True)

    print("Setting up file system observer...", flush=True)
    try:
        event_handler = CSVFileHandler(watch_dir, time_window, model_file, network_type, protocol_priority)
        observer = Observer()
        observer.schedule(event_handler, watch_dir, recursive=False)
        observer.start()
        print(f"Monitoring directory {watch_dir} for new CSV files...", flush=True)
    except Exception as e:
        print(f"Error setting up file system observer: {str(e)}", flush=True)
        sys.exit(1)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Received KeyboardInterrupt. Stopping observer...", flush=True)
        observer.stop()
        print("Stopped monitoring directory.", flush=True)
    except Exception as e:
        print(f"Unexpected error during monitoring: {str(e)}", flush=True)
    finally:
        observer.join()
        print("Observer has been fully stopped.", flush=True)

if __name__ == "__main__":
    print("Starting train_dos_model.py...", flush=True)
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = script_dir
        watch_dir = os.path.join(project_dir, "store")

        if not os.path.exists(watch_dir):
            print(f"Watch directory {watch_dir} does not exist. Creating it...", flush=True)
            os.makedirs(watch_dir)
            print(f"Successfully created directory: {watch_dir}", flush=True)
        else:
            print(f"Directory already exists: {watch_dir}", flush=True)

        # Test the Observer
        print("Testing watchdog Observer...", flush=True)
        try:
            observer = Observer()
            observer.start()
            print("Observer started successfully!", flush=True)
            observer.stop()
            observer.join()
        except Exception as e:
            print(f"Error starting watchdog Observer: {str(e)}", flush=True)
            sys.exit(1)

        # Add network type and protocol priority arguments
        if len(sys.argv) != 3:
            print("Usage: python train_dos_model.py <network_type> <protocol_priority>")
            print("network_type: 'home', 'enterprise', or 'cloud'")
            print("protocol_priority: 'tcp', 'udp', or 'icmp'")
            sys.exit(1)

        network_type = sys.argv[1].lower()
        if network_type not in ["home", "enterprise", "cloud"]:
            print("Error: network_type must be 'home', 'enterprise', or 'cloud'")
            sys.exit(1)

        protocol_priority = sys.argv[2].lower()
        if protocol_priority not in ["tcp", "udp", "icmp"]:
            print("Error: protocol_priority must be 'tcp', 'udp', or 'icmp'")
            sys.exit(1)

        time_window = 1  # Reduced from 5 to 1 to create more time windows
        model_file = "dos_model.joblib"
        monitor_directory(watch_dir, time_window, model_file, network_type, protocol_priority)
    except Exception as e:
        print(f"An error occurred in main: {str(e)}", flush=True)
        sys.exit(1)