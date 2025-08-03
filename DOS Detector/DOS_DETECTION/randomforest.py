import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import joblib
import os
import time
import sys
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Ensure output is unbuffered for immediate printing
sys.stdout.reconfigure(line_buffering=True)

# Step 1: Parse the raw packet data from the CSV
def parse_packet_data(csv_file):
    """
    Parse packet data from a CSV file into a list of packet dictionaries.
    
    Args:
        csv_file (str): Path to the CSV file.
    
    Returns:
        list: List of packet dictionaries.
    """
    try:
        # Read the CSV file into a DataFrame
        df = pd.read_csv(csv_file)
        packets = df.to_dict('records')
        return packets
    except Exception as e:
        print(f"Error parsing packet data: {str(e)}", flush=True)
        return []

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
        
        # Check if the packet belongs to the current window
        if packet_time < window_start + time_window:
            window_packets.append(packet)
        else:
            # Process the current window
            if window_packets:
                features.append(compute_window_features(window_packets, window_start, time_window))
            
            # Start a new window
            window_start = packet_time
            window_packets = [packet]
    
    # Process the last window
    if window_packets:
        features.append(compute_window_features(window_packets, window_start, time_window))
    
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
    
    # Compute z-score of IPAT (simplified: assuming global mean/std are known or computed separately)
    global_mean_ipat = 0.25  # Example value (should be computed from all windows)
    global_std_ipat = 0.05   # Example value
    z_score_ipat = (mean_ipat - global_mean_ipat) / global_std_ipat if global_std_ipat > 0 else 0
    
    # Compute source IP statistics
    source_ips = [p['source IP'] for p in window_packets]
    unique_source_ips = len(set(source_ips))
    packet_count_per_ip = packet_count / unique_source_ips if unique_source_ips > 0 else 0
    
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
        'label': label
    }

# Step 3: Train the Random Forest model
def train_model(features):
    """
    Train a Random Forest model on the extracted features.
    
    Args:
        features (list): List of feature dictionaries.
    
    Returns:
        tuple: (model, X_train, X_test, y_train, y_test)
    """
    if not features:
        print("No features available for training.", flush=True)
        return None, None, None, None, None
    
    # Convert features to a DataFrame
    df = pd.DataFrame(features)
    X = df[['packet_flow_rate', 'mean_packet_size', 'std_packet_size',
            'mean_ipat', 'std_ipat', 'z_score_ipat', 'unique_source_ips',
            'packet_count_per_ip', 'max_packet_size']]
    y = df['label']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    print("Model Evaluation:", flush=True)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}", flush=True)
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.2f}", flush=True)
    print(f"Recall: {recall_score(y_test, y_pred, zero_division=0):.2f}", flush=True)
    print(f"F1-Score: {f1_score(y_test, y_pred, zero_division=0):.2f}", flush=True)
    
    return model, X_train, X_test, y_train, y_test

# Step 4: Process the CSV file and train the model
def process_csv_file(csv_file, time_window=5, model_file="dos_model.joblib"):
    """
    Load a CSV file, extract features, train a model, and save it.
    
    Args:
        csv_file (str): Path to the CSV file.
        time_window (float): Size of the time window in seconds.
        model_file (str): Path to save the trained model.
    """
    # Parse the packet data directly from the file
    print(f"Loading CSV file: {csv_file}", flush=True)
    packets = parse_packet_data(csv_file)
    if not packets:
        print("No packets parsed from the CSV file.", flush=True)
        return False
    
    # Extract features
    print("Extracting features...", flush=True)
    features = extract_features_from_packets(packets, time_window)
    if not features:
        print("No features extracted.", flush=True)
        return False
    
    # Train the model
    print("Training the model...", flush=True)
    model, X_train, X_test, y_train, y_test = train_model(features)
    if model is None:
        print("Model training failed.", flush=True)
        return False
    
    # Save the model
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
    def __init__(self, watch_dir, time_window, model_file):
        """
        Initialize the file handler.
        
        Args:
            watch_dir (str): Directory to monitor for new CSV files.
            time_window (float): Size of the time window in seconds.
            model_file (str): Path to save the trained model.
        """
        self.watch_dir = watch_dir
        self.time_window = time_window
        self.model_file = model_file

    def on_created(self, event):
        """
        Called when a file or directory is created.
        
        Args:
            event: Event object representing the file system event.
        """
        if event.is_directory:
            return
        if event.src_path.endswith('.csv'):
            print(f"New CSV file detected: {event.src_path}", flush=True)
            # Wait briefly to ensure the file is fully written
            time.sleep(1)
            # Process the new CSV file
            success = process_csv_file(event.src_path, self.time_window, self.model_file)
            if success:
                print(f"Successfully trained model using {event.src_path} and saved to {self.model_file}", flush=True)
            else:
                print(f"Failed to train model using {event.src_path}", flush=True)

# Main function to monitor the directory and process new CSV files
def monitor_directory(watch_dir, time_window=5, model_file="dos_model.joblib"):
    """
    Monitor a directory for new CSV files and train a model when a new file is detected.
    
    Args:
        watch_dir (str): Directory to monitor for new CSV files.
        time_window (float): Size of the time window in seconds.
        model_file (str): Path to save the trained model.
    """
    # Ensure the watch directory exists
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

    # Check if there are existing CSV files in the directory
    print(f"Looking for existing CSV files in {watch_dir}...", flush=True)
    try:
        csv_files = [f for f in os.listdir(watch_dir) if f.endswith('.csv')]
        if csv_files:
            # Sort by modification time (newest first) and process the latest CSV file
            csv_files.sort(key=lambda x: os.path.getmtime(os.path.join(watch_dir, x)), reverse=True)
            latest_csv = os.path.join(watch_dir, csv_files[0])
            print(f"Found existing CSV file: {latest_csv}", flush=True)
            success = process_csv_file(latest_csv, time_window, model_file)
            if success:
                print(f"Successfully trained model using existing file {latest_csv}", flush=True)
            else:
                print(f"Failed to train model using existing file {latest_csv}", flush=True)
        else:
            print(f"No existing CSV files found in {watch_dir}.", flush=True)
    except Exception as e:
        print(f"Error checking for existing CSV files: {str(e)}", flush=True)

    # Set up the file system observer
    print("Setting up file system observer...", flush=True)
    try:
        event_handler = CSVFileHandler(watch_dir, time_window, model_file)
        observer = Observer()
        observer.schedule(event_handler, watch_dir, recursive=False)
        observer.start()
        print(f"Monitoring directory {watch_dir} for new CSV files...", flush=True)
    except Exception as e:
        print(f"Error setting up file system observer: {str(e)}", flush=True)
        sys.exit(1)

    try:
        while True:
            time.sleep(1)  # Keep the script running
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
        # Determine the project root directory (the directory containing this script)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        print(f"Script directory: {script_dir}", flush=True)
        
        # The project root is the parent directory of the script
        project_dir = script_dir
        print(f"Project directory set to: {project_dir}", flush=True)
        
        # Define the store directory as a subfolder of the project root
        watch_dir = os.path.join(project_dir, "store")
        print(f"Monitoring directory set to: {watch_dir}", flush=True)

        # Ensure the watch directory exists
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

        time_window = 5
        model_file = "dos_model.joblib"
        monitor_directory(watch_dir, time_window, model_file)
    except Exception as e:
        print(f"An error occurred in main: {str(e)}", flush=True)
        sys.exit(1)