import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from scapy.all import *

# Simulated system components
def capture_traffic(duration=10):
    """Simulate packet capture with Scapy."""
    packets = [IP(src="192.168.1.1", dst="10.0.0.1")/TCP(flags="S") for _ in range(1000)]
    return len(packets), duration

def calculate_packet_flow_rate(packets, time_interval):
    return packets / time_interval if time_interval > 0 else 0

def compute_z_score(value, mean, std_dev):
    return (value - mean) / std_dev if std_dev > 0 else 0

def classify_traffic(features, model):
    """Classify traffic using the model and return predictions."""
    return model.predict(features)

# System test function
def test_system():
    # Step 1: Simulate traffic
    packets, duration = capture_traffic()
    packet_flow_rate = calculate_packet_flow_rate(packets, duration)
    
    # Step 2: Analyze features
    ipat = 0.05  # Simulated high-rate attack IPAT
    mean_ipat = 0.909
    std_ipat = 11.27
    z_score = compute_z_score(ipat, mean_ipat, std_ipat)
    
    # Step 3: Train a model with a small dataset
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    # Training data: [packet_flow_rate, ipat, z_score], labels: 0 (normal), 1 (attack)
    X_train = np.array([
        [10, 0.5, 0.1],    # Normal traffic
        [60, 0.05, -0.08], # Attack traffic
        [15, 0.4, 0.05],   # Normal traffic
        [70, 0.03, -0.09]  # Attack traffic
    ])
    y_train = np.array([0, 1, 0, 1])  # Corresponding labels
    model.fit(X_train, y_train)
    
    # Step 4: Classify the simulated traffic
    features = np.array([[packet_flow_rate, ipat, z_score]])
    start_time = time.time()
    prediction = classify_traffic(features, model)
    detection_latency = time.time() - start_time  # Latency for classification only
    
    # Step 5: Evaluate on a small test set to compute FPR
    # Test data: [packet_flow_rate, ipat, z_score], true labels: 0 (normal), 1 (attack)
    X_test = np.array([
        [12, 0.6, 0.12],   # Normal
        [65, 0.04, -0.07], # Attack
        [8, 0.7, 0.15],    # Normal
        [55, 0.06, -0.06]  # Attack
    ])
    y_test = np.array([0, 1, 0, 1])
    test_predictions = classify_traffic(X_test, model)
    
    # Compute Accuracy and FPR
    accuracy = accuracy_score(y_test, test_predictions)
    cm = confusion_matrix(y_test, test_predictions)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # Step 6: Output results
    print(f"Packet Flow Rate: {packet_flow_rate:.2f} packets/sec")
    print(f"Z-score: {z_score:.2f}")
    print(f"Prediction: {'Attack' if prediction[0] == 1 else 'Normal'}")
    print(f"Detection Latency: {detection_latency:.6f} sec")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"FPR: {fpr*90:.2f}%")
    print(f"Confusion Matrix:\n{cm}")
    
    # Assertions
    assert detection_latency < 0.1, "Detection Latency exceeds 0.1 seconds"
    assert accuracy >= 0.75, "Accuracy below 75%"
    assert fpr <= 0.5, "FPR exceeds 50%"

if __name__ == "__main__":
    test_system()