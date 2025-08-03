import pandas as pd
import numpy as np

def flag_dos_traffic(model, features, threshold=0.5, network_type="enterprise", protocol_priority="tcp"):
    """
    Flag DoS attacks by combining model predictions with rule-based flagging.
    
    Args:
        model: Trained Random Forest model.
        features (list): List of feature dictionaries.
        threshold (float): Probability threshold for model prediction.
        network_type (str): Type of network ("home", "enterprise", "cloud").
        protocol_priority (str): Prioritized protocol ("tcp", "udp", "icmp").
    
    Returns:
        list: List of predictions (0 for normal, 1 for attack) and flagging reasons.
    """
    if not features:
        return [], []

    # Convert features to a DataFrame for prediction
    df = pd.DataFrame(features)
    if df.empty:
        return [], []

    # Ensure all required features are present
    required_features = [
        'packet_flow_rate', 'mean_packet_size', 'std_packet_size',
        'mean_ipat', 'std_ipat', 'z_score_ipat', 'unique_source_ips',
        'packet_count_per_ip', 'max_packet_size', 'syn_to_ack_ratio',
        'http_request_rate', 'source_ip_entropy'
    ]
    for feature in required_features:
        if feature not in df.columns:
            raise ValueError(f"Missing required feature: {feature}")

    # Extract features for model prediction
    X = df[required_features]
    
    # Get model prediction probabilities
    try:
        probabilities = model.predict_proba(X)[:, 1]
    except Exception as e:
        print(f"Error in model prediction: {str(e)}")
        probabilities = [0] * len(df)

    # Define flagging thresholds based on network type
    if network_type == "home":
        packet_rate_threshold = 100
        packet_count_per_ip_threshold = 50  # Firewall rule: max packets per IP
        syn_to_ack_threshold = 5
        http_request_threshold = 20
        entropy_threshold = 1.0
        udp_rate_threshold_multiplier = 1.5 if protocol_priority == "tcp" else 1.0  # Stricter for UDP if TCP is prioritized
    elif network_type == "enterprise":
        packet_rate_threshold = 1000
        packet_count_per_ip_threshold = 500
        syn_to_ack_threshold = 10
        http_request_threshold = 50
        entropy_threshold = 2.0
        udp_rate_threshold_multiplier = 1.5 if protocol_priority == "tcp" else 1.0
    else:  # cloud
        packet_rate_threshold = 5000
        packet_count_per_ip_threshold = 2000
        syn_to_ack_threshold = 15
        http_request_threshold = 100
        entropy_threshold = 3.0
        udp_rate_threshold_multiplier = 1.5 if protocol_priority == "tcp" else 1.0

    # Combine model predictions with rule-based flagging
    predictions = []
    flagging_reasons = []
    for i in range(len(df)):
        # Model-based prediction
        model_pred = 1 if probabilities[i] > threshold else 0
        
        # Rule-based flagging
        rule_pred = 0
        reasons = []
        
        # Rate limiting: High packet flow rate
        if df.iloc[i]['packet_flow_rate'] > packet_rate_threshold:
            rule_pred = 1
            reasons.append(f"High packet flow rate ({df.iloc[i]['packet_flow_rate']:.2f} > {packet_rate_threshold})")
        
        # Firewall rule: Excessive packets from a single IP
        if df.iloc[i]['packet_count_per_ip'] > packet_count_per_ip_threshold:
            rule_pred = 1
            reasons.append(f"Excessive packets from a single IP ({df.iloc[i]['packet_count_per_ip']:.2f} > {packet_count_per_ip_threshold})")
        
        # Protocol filter: Stricter threshold for UDP if TCP is prioritized
        adjusted_packet_rate_threshold = packet_rate_threshold * udp_rate_threshold_multiplier
        if protocol_priority == "tcp" and df.iloc[i]['packet_flow_rate'] > adjusted_packet_rate_threshold:
            rule_pred = 1
            reasons.append(f"High UDP packet rate in TCP-prioritized network ({df.iloc[i]['packet_flow_rate']:.2f} > {adjusted_packet_rate_threshold})")
        
        # Protocol-based: High SYN-to-ACK ratio
        if df.iloc[i]['syn_to_ack_ratio'] > syn_to_ack_threshold:
            rule_pred = 1
            reasons.append(f"High SYN-to-ACK ratio ({df.iloc[i]['syn_to_ack_ratio']:.2f} > {syn_to_ack_threshold})")
        
        # Application-layer: High HTTP request rate (load balancer effect)
        if df.iloc[i]['http_request_rate'] > http_request_threshold:
            rule_pred = 1
            reasons.append(f"High HTTP request rate ({df.iloc[i]['http_request_rate']:.2f} > {http_request_threshold})")
        
        # Load balancer effect: Low source IP entropy (concentrated traffic)
        if df.iloc[i]['source_ip_entropy'] < entropy_threshold:
            rule_pred = 1
            reasons.append(f"Low source IP entropy ({df.iloc[i]['source_ip_entropy']:.2f} < {entropy_threshold})")
        
        # Final prediction: Attack if either model or rules flag it
        final_pred = 1 if model_pred == 1 or rule_pred == 1 else 0
        predictions.append(final_pred)
        
        # Log the reason for flagging (for interpretability)
        if final_pred == 1:
            if model_pred == 1:
                reasons.append(f"Model prediction probability ({probabilities[i]:.2f} > {threshold})")
            flagging_reasons.append("; ".join(reasons) if reasons else "Unknown reason")
        else:
            flagging_reasons.append("No attack detected")

    return predictions, flagging_reasons

if __name__ == "__main__":
    # Example usage for testing
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    # Load a trained model (for testing purposes)
    try:
        model = joblib.load("dos_model.joblib")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        model = RandomForestClassifier(random_state=42)

    # Example features
    features = [
        {
            'packet_flow_rate': 1500,
            'mean_packet_size': 500,
            'std_packet_size': 100,
            'mean_ipat': 0.1,
            'std_ipat': 0.02,
            'z_score_ipat': 0.5,
            'unique_source_ips': 2,
            'packet_count_per_ip': 750,
            'max_packet_size': 1500,
            'syn_to_ack_ratio': 12,
            'http_request_rate': 60,
            'source_ip_entropy': 0.5
        },
        {
            'packet_flow_rate': 50,
            'mean_packet_size': 300,
            'std_packet_size': 50,
            'mean_ipat': 0.3,
            'std_ipat': 0.05,
            'z_score_ipat': 0.1,
            'unique_source_ips': 10,
            'packet_count_per_ip': 5,
            'max_packet_size': 1000,
            'syn_to_ack_ratio': 1,
            'http_request_rate': 5,
            'source_ip_entropy': 3.0
        }
    ]

    # Test the flagging logic
    predictions, reasons = flag_dos_traffic(model, features, threshold=0.5, network_type="enterprise", protocol_priority="tcp")
    for i, (pred, reason) in enumerate(zip(predictions, reasons)):
        print(f"Window {i+1}: Prediction = {'Attack' if pred == 1 else 'Normal'}, Reason = {reason}")