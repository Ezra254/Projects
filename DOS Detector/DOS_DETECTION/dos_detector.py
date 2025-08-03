import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from collections import Counter
import math

def parse_packet_data(packet_text):
    if not packet_text.strip():
        return []
    
    packets = []
    lines = packet_text.split('\n')
    if not lines or not lines[0].strip():
        return []
    
    # Normalize header: handle both quoted and unquoted
    header_line = lines[0].strip()
    if header_line.startswith('"') and header_line.endswith('"'):
        headers = header_line.strip('"').split('","')
    else:
        headers = header_line.split(',')
    
    for line in lines[1:]:
        if not line.strip():
            continue
        # Handle both quoted and unquoted data rows
        if line.startswith('"') and line.endswith('"'):
            values = line.strip('"').split('","')
        else:
            values = line.strip().split(',')
        packet = dict(zip(headers, values))
        try:
            packet['time'] = float(packet['time'])
            packet['packet length'] = float(packet['packet length']) if packet['packet length'] else 0
            packet['packet length'] = max(0, packet['packet length'])
            if 'label' in packet:
                packet['label'] = int(packet['label'])
        except (ValueError, KeyError):
            continue
        packets.append(packet)
    return packets

def extract_features_from_packets(packets, time_window=10):
    if not packets:
        return []

    windows = []
    start_time = packets[0]['time']
    current_window = []

    for packet in packets:
        if packet['time'] - start_time <= time_window:
            current_window.append(packet)
        else:
            if current_window:
                features = compute_window_features(current_window, start_time, time_window)
                windows.append(features)
            start_time = packet['time']
            current_window = [packet]

    if current_window:
        features = compute_window_features(current_window, start_time, time_window)
        windows.append(features)

    print(f"Total number of windows: {len(windows)}")
    attack_windows = sum(1 for window in windows if window['label'] == 1)
    print(f"Number of attack windows (label=1): {attack_windows}")
    normal_windows = sum(1 for window in windows if window['label'] == 0)
    print(f"Number of normal windows (label=0): {normal_windows}")

    return windows

def compute_window_features(window_packets, window_start, time_window):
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
    
    # Compute z-score of IPAT (using same global values as training script)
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
    
    # Determine label
    if 'label' in window_packets[0]:
        attack_packets = sum(1 for p in window_packets if p['label'] == 1)
        normal_packets = sum(1 for p in window_packets if p['label'] == 0)
        label = 1 if attack_packets > normal_packets else 0
    else:
        label = 1 if any('Flood' in p['information'] for p in window_packets) else 0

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

def train_and_analyze(packet_text, time_window=10, threshold=0.3):
    packets = parse_packet_data(packet_text)
    if not packets:
        return None, None, None, [], None, None

    features = extract_features_from_packets(packets, time_window)
    if not features:
        return None, None, None, [], None, None

    df = pd.DataFrame(features)
    X = df[['packet_flow_rate', 'mean_packet_size', 'std_packet_size', 'mean_ipat', 'std_ipat', 
            'z_score_ipat', 'unique_source_ips', 'packet_count_per_ip', 'max_packet_size', 
            'syn_to_ack_ratio', 'http_request_rate', 'source_ip_entropy']]
    y = df['label']

    print(f"Number of samples (n_samples): {len(X)}")
    print(f"Unique labels in y: {np.unique(y)}")

    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        print(f"Error: Training data contains only one class: {unique_labels}")
        return None, None, None, [], None, None

    class_counts = pd.Series(y).value_counts()
    print(f"Class distribution: {class_counts.to_dict()}")
    min_class_count = class_counts.min()
    if min_class_count < 2:
        print(f"Error: The least populated class has only {min_class_count} sample(s)")
        return None, None, None, [], None, None

    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    cv = 5
    if len(X) >= cv:
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring='f1')
        print(f"Cross-Validation F1-Scores: {cv_scores}")
        print(f"Average F1-Score: {cv_scores.mean()}")
    else:
        print(f"Skipping cross-validation: n_samples ({len(X)}) < cv ({cv})")

    if len(X) > 2:
        try:
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
            print(f"Unique labels in y_train: {np.unique(y_train)}")
            model.fit(X_train, y_train)
            probabilities = model.predict_proba(X)
            if probabilities.shape[1] == 2:
                predictions = (probabilities[:, 1] >= threshold).astype(int)
                val_prob = model.predict_proba(X_val)
                val_pred = (val_prob[:, 1] >= threshold).astype(int) if val_prob.shape[1] == 2 else np.array([y_train.iloc[0]] * len(X_val))
            else:
                print("Only one class detected in training data")
                predictions = np.array([y_train.iloc[0]] * len(X))
                val_pred = np.array([y_train.iloc[0]] * len(X_val))
        except ValueError as e:
            print(f"Error during split: {str(e)}. Training on full dataset")
            model.fit(X, y)
            probabilities = model.predict_proba(X)
            if probabilities.shape[1] == 2:
                predictions = (probabilities[:, 1] >= threshold).astype(int)
                val_pred = (probabilities[:, 1] >= threshold).astype(int)
            else:
                predictions = np.array([y.iloc[0]] * len(X))
                val_pred = np.array([y.iloc[0]] * len(X))
            y_val = y
    else:
        print("Training on full dataset due to insufficient samples")
        model.fit(X, y)
        probabilities = model.predict_proba(X)
        if probabilities.shape[1] == 2:
            predictions = (probabilities[:, 1] >= threshold).astype(int)
            val_pred = (probabilities[:, 1] >= threshold).astype(int)
        else:
            predictions = np.array([y.iloc[0]] * len(X))
            val_pred = np.array([y.iloc[0]] * len(X))
        y_val = y

    print(f"Predictions (pred): {predictions.tolist()}")
    print(f"Number of predicted attacks (sum(pred)): {sum(predictions)}")

    features_no_label = [
        {k: v for k, v in feature.items() if k != 'label'}
        for feature in features
    ]

    return model, predictions, probabilities, features_no_label, y_val, val_pred

def detect_dos(model, features, threshold=0.3, network_type="Enterprise"):
    df = pd.DataFrame(features)
    X = df[['packet_flow_rate', 'mean_packet_size', 'std_packet_size', 'mean_ipat', 'std_ipat', 
            'z_score_ipat', 'unique_source_ips', 'packet_count_per_ip', 'max_packet_size', 
            'syn_to_ack_ratio', 'http_request_rate', 'source_ip_entropy']]
    
    network_thresholds = {
        "Home": threshold * 0.8,
        "Enterprise": threshold,
        "Cloud": threshold * 1.2
    }
    adjusted_threshold = network_thresholds.get(network_type, threshold)
    
    probabilities = model.predict_proba(X)
    if probabilities.shape[1] == 2:
        predictions = (probabilities[:, 1] >= adjusted_threshold).astype(int)
    else:
        predictions = np.array([model.classes_[0]] * len(X))
    return predictions