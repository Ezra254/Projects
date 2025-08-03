import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from randomforest import detect_dos, parse_packet_data, extract_features_from_packets, train_and_analyze
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import io
import random

# Dependency check
try:
    import sklearn
except ImportError:
    st.error("scikit-learn is not installed. Please run: pip install scikit-learn")
    st.stop()

st.set_page_config(page_title="DoS Attack Detector", layout="wide")

st.title("DoS Attack Detection with Random Forest")
st.markdown("""
    Choose to simulate network traffic or upload a dataset to detect Denial of Service attacks using a Random Forest model.
""")

# **Fix: Assign mode selection correctly**
mode = st.radio("Select Mode", ["Simulate Traffic", "Upload Dataset"])

# Sidebar Configuration
st.sidebar.header("Configuration")
time_window = st.sidebar.slider("Time Window (seconds)", 1, 30, 10)
protocol_filter = st.sidebar.selectbox(
    "Filter by Protocol",
    options=["All", "TCP", "UDP", "ICMP"],
    index=0
)

# **Fix: File uploader should only appear in Upload Dataset mode**
upload_file = None
if mode == "Upload Dataset":
    upload_file = st.file_uploader("Upload Packet Capture (CSV)", type=['csv'])

# Cache model training with evaluation metrics
@st.cache_resource
def load_model(packet_text=None):
    if packet_text:
        try:
            model, predictions, probabilities, features, y_val, val_pred = train_and_analyze(packet_text)
            return model, predictions, probabilities, features, y_val, val_pred
        except Exception as e:
            st.error(f"Error training model: {str(e)}")
            return None, None, None, [], None, None
    return None, None, None, [], None, None

# Initialize empty results
data_df = pd.DataFrame()
pred = None
prob = None
y_val = None
val_pred = None

# Process data based on mode
if mode == "Simulate Traffic" and st.button("Simulate Network Traffic"):
    with st.spinner("Simulating traffic..."):
        # Generate simulated packets
        intervals = np.concatenate([
            np.random.exponential(0.5, 500),  # Normal traffic
            np.random.exponential(0.1, 500)   # Attack traffic
        ])
        timestamps = np.cumsum(intervals)

        sim_packets = [
            {
                'time': timestamps[i],
                'source_ip': "172.16.1.10" if i >= 500 else f"192.168.1.{random.randint(1, 255)}",
                'dest_ip': "192.168.1.100",
                'length': int(np.random.normal(60 if i < 500 else 80, 10 if i < 500 else 500)),
                'info': random.choice(["TCP SYN", "UDP Flood"] if i >= 500 else ["TCP", "UDP", "ICMP"])
            }
            for i in range(1000)
        ]

        # Convert to CSV-like string
        packet_text = '"time","source IP","destination IP","packet length","information"\n' + \
                      '\n'.join([f'"{p["time"]}","{p["source_ip"]}","{p["dest_ip"]}","{p["length"]}","{p["info"]}"' 
                                for p in sim_packets])

        # Train and analyze
        model, pred, prob, features, y_val, val_pred = load_model(packet_text)
        data_df = pd.DataFrame(features) if features else pd.DataFrame()

elif mode == "Upload Dataset" and upload_file is not None:
    with st.spinner("Processing uploaded dataset..."):
        try:
            packet_text = upload_file.read().decode('utf-8')
            model, pred, prob, features, y_val, val_pred = load_model(packet_text)
            data_df = pd.DataFrame(features) if features else pd.DataFrame()
        except Exception as e:
            st.error(f"Error processing uploaded file: {str(e)}")
            data_df = pd.DataFrame()

# Display results if data is available
if not data_df.empty:
    st.write(f"Analyzed Windows: {len(data_df)}")
    st.write(f"Attacks Detected: {sum(pred) if pred is not None else 0}")

    summary_df = pd.DataFrame({
        'Window': range(1, len(data_df) + 1),
        'Packet Flow Rate': data_df['packet_flow_rate'],
        'Unique Source IPs': data_df.get('unique_source_ips', [0] * len(data_df)),
        'Prediction': ['Attack' if p == 1 else 'Normal' for p in pred] if pred is not None else ['N/A'] * len(data_df)
    })

    # Simulated Traffic Plot
    fig1 = px.line(summary_df, x='Window', y='Packet Flow Rate', color='Prediction',
                   title='Simulated Traffic (Normal then Attack)' if mode == "Simulate Traffic" else 'Traffic Analysis',
                   color_discrete_map={'Attack': 'red', 'Normal': 'green'})
    st.plotly_chart(fig1)

    # Unique Source IPs Plot
    fig2 = px.line(summary_df, x='Window', y='Unique Source IPs',
                   title='Unique Source IPs in Simulation' if mode == "Simulate Traffic" else 'Unique Source IPs in Dataset',
                   labels={'Unique Source IPs': 'Count'})
    st.plotly_chart(fig2)

    # Model Evaluation
    if y_val is not None and val_pred is not None:
        st.subheader("Model Evaluation")
        accuracy = accuracy_score(y_val, val_pred)
        precision = precision_score(y_val, val_pred, zero_division=0)
        recall = recall_score(y_val, val_pred, zero_division=0)
        f1 = f1_score(y_val, val_pred, zero_division=0)

        st.write(f"Accuracy: {accuracy:.2f}")
        st.write(f"Precision: {precision:.2f}")
        st.write(f"Recall: {recall:.2f}")
        st.write(f"F1-Score: {f1:.2f}")
    else:
        st.warning("Evaluation metrics not available.")

# Instructions if no data
if data_df.empty:
    if mode == "Simulate Traffic":
        st.info("Click 'Simulate Network Traffic' to generate and analyze traffic.")
    else:
        st.info("Upload a CSV file to analyze the dataset.")

# Download Results
if not data_df.empty:
    csv = data_df.assign(
        Prediction=pred if pred is not None else [0] * len(data_df),
        Attack_Probability=prob[:, 1] if prob is not None and prob.shape[1] > 1 else [0] * len(data_df)
    ).to_csv(index=False)
    st.download_button(
        label="Download Results",
        data=csv,
        file_name="dos_results.csv",
        mime="text/csv"
    )
