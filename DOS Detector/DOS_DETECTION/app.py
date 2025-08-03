import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scapy.all import sniff, IP, TCP, UDP, rdpcap
import joblib
import os
import time
from collections import deque

from dos_detector import parse_packet_data, extract_features_from_packets, train_and_analyze, detect_dos

script_dir = os.path.dirname(os.path.abspath(__file__))
pretrained_model_path = os.path.join(script_dir, "dos_model.joblib")

# Define feature names globally
feature_names = ['packet_flow_rate', 'mean_packet_size', 'std_packet_size', 
                 'mean_ipat', 'std_ipat', 'z_score_ipat', 'unique_source_ips', 
                 'packet_count_per_ip', 'max_packet_size', 'syn_to_ack_ratio', 
                 'http_request_rate', 'source_ip_entropy']

st.markdown("""
    <style>
    body {
        background-image: url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3");
        background-size: cover;
        background-attachment: fixed;
    }
    .stApp {
        background: rgba(0, 0, 0, 0.85);
        border-radius: 15px;
        padding: 30px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    h1, h2, h3, h4, h5, h6 {
        color: #00d4ff;
        font-family: 'Arial', sans-serif;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    p, div, span, label, .stMarkdown, .stText {
        color: #e0e0e0;
        font-family: 'Arial', sans-serif;
        font-size: 16px;
    }
    .stButton>button {
        background-color: #00d4ff;
        color: #1a1a1a;
        border-radius: 8px;
        font-weight: bold;
        border: none;
        padding: 10px 20px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #00b0d6;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
    }
    .stSidebar .stRadio > label, .stSidebar .stSlider > label, .stSidebar .stSelectbox > label {
        color: #00d4ff;
        font-weight: bold;
    }
    .stSidebar .stRadio > div > label, .stSidebar .stSelectbox > div > div {
        color: #e0e0e0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'results' not in st.session_state:
    st.session_state.results = {
        'data_df': pd.DataFrame(), 'pred': [], 'prob': [], 'y_val': [], 'val_pred': [], 'model': None,
        'ref_pred': [], 'dos_pred': [], 'ref_prob': [], 'dos_prob': [], 'test_df': pd.DataFrame()
    }
if 'action_triggered' not in st.session_state:
    st.session_state.action_triggered = False
if 'dataset_uploaded' not in st.session_state:
    st.session_state.dataset_uploaded = False
if 'has_both_classes' not in st.session_state:
    st.session_state.has_both_classes = False
if 'dos_model' not in st.session_state:
    st.session_state.dos_model = None
if 'ref_csv' not in st.session_state:
    st.session_state.ref_csv = None
if 'dos_csv' not in st.session_state:
    st.session_state.dos_csv = None
if 'sim_running' not in st.session_state:
    st.session_state.sim_running = False
if 'sim_packets' not in st.session_state:
    st.session_state.sim_packets = deque(maxlen=1000)  # Buffer for simulated packets
if 'sim_features' not in st.session_state:
    st.session_state.sim_features = []
if 'sim_paused' not in st.session_state:
    st.session_state.sim_paused = False
if 'sim_current_time' not in st.session_state:
    st.session_state.sim_current_time = 0.0

def reset_results():
    st.session_state.results = {
        'data_df': pd.DataFrame(), 'pred': [], 'prob': [], 'y_val': [], 'val_pred': [], 'model': None,
        'ref_pred': [], 'dos_pred': [], 'ref_prob': [], 'dos_prob': [], 'test_df': pd.DataFrame()
    }
    st.session_state.action_triggered = False
    st.session_state.dos_model = None
    st.session_state.dataset_uploaded = False
    st.session_state.has_both_classes = False

def validate_csv_content(csv_string):
    expected_columns = ["time", "source IP", "destination IP", "packet length", "information", "label"]
    lines = csv_string.strip().split('\n')
    if not lines:
        return False, "CSV is empty"
    
    header = lines[0].strip().replace('"', '')
    header_columns = header.split(',')
    if header_columns != expected_columns:
        return False, f"Invalid header. Expected: {','.join(expected_columns)}, Got: {header}"
    
    for i, line in enumerate(lines[1:], start=2):
        parts = line.strip().split(',')
        if len(parts) != 6:
            return False, f"Invalid number of columns at line {i}: expected 6, got {len(parts)}"
        try:
            float(parts[0].strip('"'))  # time
            for ip in (parts[1].strip('"'), parts[2].strip('"')):  # source IP, destination IP
                octets = ip.split('.')
                if len(octets) != 4 or not all(0 <= int(octet) <= 255 for octet in octets):
                    return False, f"Invalid IP address at line {i}: {ip}"
            int(parts[3].strip('"'))  # packet length
            label = int(parts[5].strip('"'))  # label
            if label not in (0, 1):
                return False, f"Invalid label at line {i}: {label}, must be 0 or 1"
        except ValueError as e:
            return False, f"Invalid data at line {i}: {str(e)}"
    return True, ""

def check_labels(csv_string):
    lines = csv_string.strip().split('\n')[1:]
    labels = set()
    for line in lines:
        if line.strip():
            label = int(line.strip().split(',')[-1].strip('"'))
            labels.add(label)
        if len(labels) == 2:
            return True
    return labels

def generate_test_dataset():
    normal_packets = 250
    attack_packets = 250
    sim_packets = []
    current_time = 0.0

    for _ in range(normal_packets):
        sim_packets.append({
            'time': current_time,
            'source IP': f"192.168.68.{np.random.randint(10, 50)}",
            'destination IP': "192.168.68.50",
            'packet length': 98,
            'information': "ICMP",
            'label': 0
        })
        current_time += np.random.uniform(0.5, 1.5)

    for _ in range(attack_packets):
        sim_packets.append({
            'time': current_time,
            'source IP': "192.168.68.100",
            'destination IP': "192.168.68.50",
            'packet length': 40,
            'information': "TCP SYN",
            'label': 1
        })
        current_time += np.random.exponential(0.02)

    packet_text = '"time","source IP","destination IP","packet length","information","label"\n' + \
                  '\n'.join([f'"{p["time"]}","{p["source IP"]}","{p["destination IP"]}",'
                            f'"{p["packet length"]}","{p["information"]}","{p["label"]}"'
                            for p in sim_packets])
    return packet_text

def simulate_network_traffic(current_time, attack_probability=0.3):
    """Generate a single simulated packet."""
    if np.random.random() < attack_probability:
        packet = {
            'time': current_time,
            'source IP': f"192.168.68.{np.random.randint(100, 150)}",
            'destination IP': "192.168.68.50",
            'packet length': 40,
            'information': "TCP SYN",
            'label': 1
        }
    else:
        packet = {
            'time': current_time,
            'source IP': f"192.168.68.{np.random.randint(10, 50)}",
            'destination IP': "192.168.68.50",
            'packet length': np.random.randint(64, 1500),
            'information': np.random.choice(["ICMP", "TCP", "UDP", "HTTP"]),
            'label': 0
        }
    return packet

def combine_with_synthetic(csv_string, synthetic_data):
    original_lines = csv_string.strip().split('\n')
    synthetic_lines = synthetic_data.strip().split('\n')[1:]
    combined_lines = original_lines + synthetic_lines
    return '\n'.join(combined_lines)

def load_model(packet_text, network_type):
    try:
        model, pred, prob, features, y_val, val_pred = train_and_analyze(packet_text, time_window, threshold=threshold)
        return model, pred, prob, features, y_val, val_pred
    except Exception as e:
        st.error(f"Error in training: {str(e)}")
        return None, [], [], [], [], []

st.sidebar.header("Configuration")
time_window = st.sidebar.slider("Time Window (seconds)", 1, 30, 5)
threshold = st.sidebar.slider("Prediction Threshold", 0.1, 0.9, 0.3, 0.05)
network_type = st.sidebar.selectbox("Network Type", ["Home", "Enterprise", "Cloud"])
attack_prob = st.sidebar.slider("Attack Probability in Simulation", 0.0, 1.0, 0.3)

st.title("DoS Attack Detector")

st.header("Upload Reference (Normal Traffic)")
ref_type = st.radio("Upload Type", ["CSV (Train Model)", "Model (.joblib)"], key="ref_type")
ref_file = st.file_uploader("Upload Reference File", type=['csv', 'joblib'], key="ref_upload")
if ref_file is not None:
    reset_results()
    if ref_type == "CSV (Train Model)" and ref_file.name.endswith('.csv'):
        packet_text = ref_file.read().decode('utf-8')
        is_valid, error_message = validate_csv_content(packet_text)
        if not is_valid:
            st.error(f"Reference CSV validation failed: {error_message}")
        else:
            st.session_state.ref_csv = packet_text
            st.success("Reference CSV uploaded successfully!")
    elif ref_type == "Model (.joblib)" and ref_file.name.endswith('.joblib'):
        with st.spinner("Loading reference model..."):
            temp_model_path = os.path.join(script_dir, "temp_ref_model.joblib")
            with open(temp_model_path, 'wb') as f:
                f.write(ref_file.read())
            model = joblib.load(temp_model_path)
            os.remove(temp_model_path)
            st.session_state.results['model'] = model
            st.session_state.dataset_uploaded = True
            st.session_state.has_both_classes = True
            st.success("Reference model loaded successfully!")
    else:
        st.error("File type mismatch with selected upload type.")

st.header("Upload DoS-Experienced Data")
dos_type = st.radio("Upload Type", ["CSV (Train Model)", "Model (.joblib)"], key="dos_type")
dos_file = st.file_uploader("Upload DoS File", type=['csv', 'joblib'], key="dos_upload")
if dos_file is not None:
    if dos_type == "CSV (Train Model)" and dos_file.name.endswith('.csv'):
        packet_text = dos_file.read().decode('utf-8')
        is_valid, error_message = validate_csv_content(packet_text)
        if not is_valid:
            st.error(f"DoS CSV validation failed: {error_message}")
        else:
            st.session_state.dos_csv = packet_text
            st.success("DoS CSV uploaded successfully!")
    elif dos_type == "Model (.joblib)" and dos_file.name.endswith('.joblib'):
        with st.spinner("Loading DoS model..."):
            temp_model_path = os.path.join(script_dir, "temp_dos_model.joblib")
            with open(temp_model_path, 'wb') as f:
                f.write(dos_file.read())
            model = joblib.load(temp_model_path)
            os.remove(temp_model_path)
            st.session_state.dos_model = model
            st.success("DoS model loaded successfully!")
    else:
        st.error("File type mismatch with selected upload type.")

st.header("Generate Models from CSVs")
both_csvs_loaded = (st.session_state.ref_csv is not None and st.session_state.dos_csv is not None and
                    ref_type == "CSV (Train Model)" and dos_type == "CSV (Train Model)")
if st.button("Generate Models", disabled=not both_csvs_loaded):
    with st.spinner("Training models..."):
        reset_results()
        synthetic_data = generate_test_dataset()

        ref_packet_text = st.session_state.ref_csv
        ref_labels = check_labels(ref_packet_text)
        st.write(f"Reference training labels: {ref_labels}")
        if ref_labels != {0, 1}:
            st.warning(f"Reference dataset has labels {ref_labels}. Augmenting with synthetic data.")
            ref_packet_text = combine_with_synthetic(ref_packet_text, synthetic_data)
            st.write(f"Augmented reference labels: {check_labels(ref_packet_text)}")
        ref_model, ref_pred, ref_prob, ref_features, ref_y_val, ref_val_pred = load_model(ref_packet_text, network_type)
        
        dos_packet_text = st.session_state.dos_csv
        dos_labels = check_labels(dos_packet_text)
        st.write(f"DoS training labels: {dos_labels}")
        if dos_labels != {0, 1}:
            st.warning(f"DoS dataset has labels {dos_labels}. Augmenting with synthetic data.")
            dos_packet_text = combine_with_synthetic(dos_packet_text, synthetic_data)
            st.write(f"Augmented DoS labels: {check_labels(dos_packet_text)}")
        dos_model, dos_pred, dos_prob, dos_features, dos_y_val, dos_val_pred = load_model(dos_packet_text, network_type)

        if ref_model and dos_model:
            st.session_state.results['model'] = ref_model
            st.session_state.dos_model = dos_model
            st.session_state.dataset_uploaded = True
            st.session_state.has_both_classes = True
            st.session_state.results['data_df'] = pd.DataFrame(ref_features)
            st.session_state.results['pred'] = ref_pred
            st.session_state.results['prob'] = ref_prob
            st.session_state.results['y_val'] = ref_y_val
            st.session_state.results['val_pred'] = ref_val_pred
            st.session_state.action_triggered = True
            st.success("Both reference and test model successfully generated!")
        else:
            st.error("Failed to generate one or both models.")

st.header("Simulate Network Traffic")
if st.session_state.results['model'] is None:
    st.warning("Please upload or train a reference model before starting simulation.")
else:
    col1, col2 = st.columns(2)
    with col1:
        # Dynamically set button label based on state
        start_label = "Continue" if st.session_state.sim_paused and not st.session_state.sim_running else "Start Simulation"
        if st.button(start_label, key="start_sim"):
            st.session_state.sim_running = True
            if not st.session_state.sim_paused:  # Fresh start
                st.session_state.sim_packets.clear()
                st.session_state.sim_features = []
                st.session_state.sim_current_time = 0.0
            st.session_state.sim_paused = False  # Reset paused state
            st.success("Simulation started!" if start_label == "Start Simulation" else "Simulation continued!")
    with col2:
        if st.button("Stop Simulation", key="stop_sim", disabled=not st.session_state.sim_running):
            st.session_state.sim_running = False
            st.session_state.sim_paused = True  # Mark as paused
            st.success("Simulation stopped!")

    sim_placeholder = st.empty()
    chart_placeholder_packet_flow = st.empty()
    chart_placeholder_unique_ips = st.empty()
    attack_count_placeholder = st.empty()
    download_placeholder = st.empty()

    if st.session_state.sim_running:
        current_time = st.session_state.sim_current_time
        while st.session_state.sim_running:
            packet = simulate_network_traffic(current_time, attack_prob)
            st.session_state.sim_packets.append(packet)
            current_time += np.random.uniform(0.01, 0.1)
            st.session_state.sim_current_time = current_time  # Update current time
            
            if len(st.session_state.sim_packets) >= 10:
                features = extract_features_from_packets(list(st.session_state.sim_packets), time_window)
                if features:
                    st.session_state.sim_features.extend(features)
                    df = pd.DataFrame(st.session_state.sim_features)
                    X = df[feature_names]
                    
                    proba = st.session_state.results['model'].predict_proba(X)
                    if proba.shape[1] == 2:
                        pred = (proba[:, 1] >= threshold).astype(int)
                    else:
                        st.warning("Reference model predicts only one class. Assuming all predictions are the known class.")
                        pred = np.full(len(X), st.session_state.results['model'].classes_[0])
                    df['Prediction'] = ['Attack' if p == 1 else 'Normal' for p in pred]
                    df['Time Window'] = range(len(df))
                    
                    attack_count = sum(1 for p in pred if p == 1)
                    sim_placeholder.write(f"Processed {len(st.session_state.sim_packets)} packets")
                    attack_count_placeholder.write(f"Detected Attacks: {attack_count}")
                    
                    # Plot Packet Flow Rate
                    fig_packet_flow = px.line(df, x='Time Window', y='packet_flow_rate', color='Prediction',
                                              color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                                              title="Simulated Packet Flow Rate")
                    chart_placeholder_packet_flow.plotly_chart(fig_packet_flow, use_container_width=True)
                    
                    # Plot Unique Source IPs
                    fig_unique_ips = px.line(df, x='Time Window', y='unique_source_ips', color='Prediction',
                                             color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                                             title="Simulated Unique Source IPs")
                    chart_placeholder_unique_ips.plotly_chart(fig_unique_ips, use_container_width=True)
            
            time.sleep(0.1)

    if st.session_state.sim_features:
        df = pd.DataFrame(st.session_state.sim_features)
        X = df[feature_names]
        proba = st.session_state.results['model'].predict_proba(X)
        if proba.shape[1] == 2:
            pred = (proba[:, 1] >= threshold).astype(int)
        else:
            st.warning("Reference model predicts only one class. Assuming all predictions are the known class.")
            pred = np.full(len(X), st.session_state.results['model'].classes_[0])
        df['Prediction'] = ['Attack' if p == 1 else 'Normal' for p in pred]
        df['Time Window'] = range(len(df))
        
        attack_count = sum(1 for p in pred if p == 1)
        sim_placeholder.write(f"Processed {len(st.session_state.sim_packets)} packets")
        attack_count_placeholder.write(f"Detected Attacks: {attack_count}")
        
        # Plot Packet Flow Rate
        fig_packet_flow = px.line(df, x='Time Window', y='packet_flow_rate', color='Prediction',
                                  color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                                  title="Simulated Packet Flow Rate")
        chart_placeholder_packet_flow.plotly_chart(fig_packet_flow, use_container_width=True)
        
        # Plot Unique Source IPs
        fig_unique_ips = px.line(df, x='Time Window', y='unique_source_ips', color='Prediction',
                                 color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                                 title="Simulated Unique Source IPs")
        chart_placeholder_unique_ips.plotly_chart(fig_unique_ips, use_container_width=True)
        
        df.to_csv("simulation_results.csv", index=False)
        with download_placeholder:
            st.download_button(
                label="Download Simulation Results as CSV",
                data=open("simulation_results.csv", "rb").read(),
                file_name="simulation_results.csv",
                mime="text/csv"
            )

if st.session_state.action_triggered:
    if not st.session_state.results['test_df'].empty:
        st.header("Model Comparison Results")
        test_df = st.session_state.results['test_df']
        ref_pred = st.session_state.results['ref_pred']
        dos_pred = st.session_state.results['dos_pred']
        y_val = st.session_state.results['y_val']

        ref_attack_count = sum(1 for p in ref_pred if p == 1)
        dos_attack_count = sum(1 for p in dos_pred if p == 1)

        st.subheader("Detected Attacks")
        st.write(f"Reference Model: {ref_attack_count} attacks detected")
        st.write(f"DoS Model: {dos_attack_count} attacks detected")

        test_df['Ref Prediction'] = ['Attack' if p == 1 else 'Normal' for p in ref_pred]
        test_df['DoS Prediction'] = ['Attack' if p == 1 else 'Normal' for p in dos_pred]
        test_df['Time Window'] = range(len(test_df))

        fig1 = px.line(test_df, x='Time Window', y='packet_flow_rate', color='Ref Prediction',
                       color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                       title="Packet Flow Rate (Reference Model)")
        fig2 = px.line(test_df, x='Time Window', y='packet_flow_rate', color='DoS Prediction',
                       color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                       title="Packet Flow Rate (DoS Model)")
        fig3 = px.line(test_df, x='Time Window', y='unique_source_ips', color='Ref Prediction',
                       color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                       title="Unique Source IPs (Reference Model)")
        fig4 = px.line(test_df, x='Time Window', y='unique_source_ips', color='DoS Prediction',
                       color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                       title="Unique Source IPs (DoS Model)")
        fig5 = go.Figure(data=[
            go.Bar(name='Reference Model', x=st.session_state.results['model'].feature_importances_, y=feature_names, orientation='h'),
            go.Bar(name='DoS Model', x=st.session_state.dos_model.feature_importances_, y=feature_names, orientation='h')
        ])
        fig5.update_layout(barmode='group', title="Feature Importance Comparison", xaxis_title="Importance")

        st.plotly_chart(fig1, key="comp_ref_packet_flow")
        st.plotly_chart(fig2, key="comp_dos_packet_flow")
        st.plotly_chart(fig3, key="comp_ref_unique_ips")
        st.plotly_chart(fig4, key="comp_dos_unique_ips")
        st.plotly_chart(fig5, key="comp_feature_importance")

        st.subheader("Model Evaluation Metrics")
        st.write("Reference Model:")
        st.write(f"Accuracy: {accuracy_score(y_val, ref_pred):.2f}")
        st.write(f"Precision: {precision_score(y_val, ref_pred, zero_division=0):.2f}")
        st.write(f"Recall: {recall_score(y_val, ref_pred, zero_division=0):.2f}")
        st.write(f"F1-Score: {f1_score(y_val, ref_pred, zero_division=0):.2f}")
        st.write("DoS Model:")
        st.write(f"Accuracy: {accuracy_score(y_val, dos_pred):.2f}")
        st.write(f"Precision: {precision_score(y_val, dos_pred, zero_division=0):.2f}")
        st.write(f"Recall: {recall_score(y_val, dos_pred, zero_division=0):.2f}")
        st.write(f"F1-Score: {f1_score(y_val, dos_pred, zero_division=0):.2f}")

        test_df.to_csv("comparison_results.csv", index=False)
        st.download_button(
            label="Download Comparison Results as CSV",
            data=open("comparison_results.csv", "rb").read(),
            file_name="comparison_results.csv",
            mime="text/csv"
        )
    elif not st.session_state.results['data_df'].empty:
        st.header("Reference Model Results")
        data_df = st.session_state.results['data_df']
        pred = st.session_state.results['pred']

        attack_count = sum(1 for p in pred if p == 1)

        st.subheader("Detected Attacks")
        st.write(f"Reference Model: {attack_count} attacks detected")

        data_df['Prediction'] = ['Attack' if p == 1 else 'Normal' for p in pred]
        data_df['Time Window'] = range(len(data_df))

        fig1 = px.line(data_df, x='Time Window', y='packet_flow_rate', color='Prediction',
                       color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                       title="Packet Flow Rate Over Time Windows")
        fig2 = px.line(data_df, x='Time Window', y='unique_source_ips', color='Prediction',
                       color_discrete_map={'Attack': 'red', 'Normal': 'teal'},
                       title="Unique Source IPs Over Time Windows")
        fig3 = go.Figure(data=[go.Bar(x=st.session_state.results['model'].feature_importances_, y=feature_names, orientation='h')])
        fig3.update_layout(title="Feature Importance", xaxis_title="Importance", yaxis_title="Feature")

        st.plotly_chart(fig1, key="ref_model_packet_flow")
        st.plotly_chart(fig2, key="ref_model_unique_ips")
        st.plotly_chart(fig3, key="ref_model_feature_importance")

        st.subheader("Model Evaluation")
        y_val = st.session_state.results['y_val']
        val_pred = st.session_state.results['val_pred']
        if y_val is not None and val_pred is not None and len(y_val) > 0 and len(val_pred) > 0:
            st.write(f"Accuracy: {accuracy_score(y_val, val_pred):.2f}")
            st.write(f"Precision: {precision_score(y_val, val_pred, zero_division=0):.2f}")
            st.write(f"Recall: {recall_score(y_val, val_pred, zero_division=0):.2f}")
            st.write(f"F1-Score: {f1_score(y_val, val_pred, zero_division=0):.2f}")
        else:
            st.warning("True labels or validation predictions are missing or empty, skipping evaluation.")

        data_df.to_csv("reference_results.csv", index=False)
        st.download_button(
            label="Download Reference Results as CSV",
            data=open("reference_results.csv", "rb").read(),
            file_name="reference_results.csv",
            mime="text/csv"
        )