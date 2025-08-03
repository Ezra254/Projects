# app.py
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

# Initialize session state
if 'results' not in st.session_state:
    st.session_state.results = {
        'data_df': pd.DataFrame(),
        'pred': None,
        'prob': None,
        'y_val': None,
        'val_pred': None
    }
if 'action_triggered' not in st.session_state:
    st.session_state.action_triggered = False
if 'dataset_uploaded' not in st.session_state:
    st.session_state.dataset_uploaded = False

st.title("DoS Attack Detection with Random Forest")
st.markdown("""
    Upload a dataset or simulate network traffic to detect Denial of Service attacks using a Random Forest model.
""")

# Sidebar Configuration
st.sidebar.header("Configuration")
time_window = st.sidebar.slider("Time Window (seconds)", 1, 30, 10)
protocol_filter = st.sidebar.selectbox(
    "Filter by Protocol",
    options=["All", "TCP", "UDP", "ICMP"],
    index=0
)

def load_model(packet_text=None):
    """Load the Random Forest model with packet data."""
    if packet_text:
        try:
            model, predictions, probabilities, features, y_val, val_pred = train_and_analyze(packet_text)
            print(f"Features in load_model: {features}")  # Debug print
            return model, predictions, probabilities, features, y_val, val_pred
        except Exception as e:
            st.error(f"Error training model: {str(e)}")
            return None, None, None, [], None, None
    return None, None, None, [], None, None

# Reset results function
def reset_results():
    st.session_state.results = {
        'data_df': pd.DataFrame(),
        'pred': None,
        'prob': None,
        'y_val': None,
        'val_pred': None
    }
    st.session_state.action_triggered = False

# Upload Dataset Section (Main Page)
st.header("Upload Dataset")
upload_file = st.file_uploader("Upload Packet Capture (CSV)", type=['csv'])

if upload_file is not None:
    with st.spinner("Processing uploaded dataset..."):
        reset_results()  # Clear previous results
        try:
            packet_text = upload_file.read().decode('utf-8')
            if not packet_text.strip():
                st.error("Uploaded CSV file is empty.")
                st.session_state.dataset_uploaded = False
            else:
                model, pred, prob, features, y_val, val_pred = load_model(packet_text)
                st.session_state.results = {
                    'data_df': pd.DataFrame(features) if features else pd.DataFrame(),
                    'pred': pred,
                    'prob': prob,
                    'y_val': y_val,
                    'val_pred': val_pred
                }
                st.session_state.action_triggered = True
                st.session_state.dataset_uploaded = True
                st.success("Dataset uploaded successfully!")
        except Exception as e:
            st.error(f"Error processing uploaded file: {str(e)}")
            st.session_state.dataset_uploaded = False

# Simulate Traffic Section (Main Page)
st.header("Simulate Network Traffic")
if st.button("Simulate Traffic", disabled=not st.session_state.dataset_uploaded):
    with st.spinner("Simulating traffic..."):
        reset_results()  # Clear previous results
        intervals = np.concatenate([
            np.random.exponential(0.5, 500),
            np.random.exponential(0.1, 500)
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

        packet_text = '"time","source IP","destination IP","packet length","information"\n' + \
                      '\n'.join([f'"{p["time"]}","{p["source_ip"]}","{p["dest_ip"]}","{p["length"]}","{p["info"]}"'
                                 for p in sim_packets])
        print(f"Packet Text: {packet_text[:100]}...")  # Debug print (truncated for brevity)
        model, pred, prob, features, y_val, val_pred = load_model(packet_text)
        st.session_state.results = {
            'data_df': pd.DataFrame(features) if features else pd.DataFrame(),
            'pred': pred,
            'prob': prob,
            'y_val': y_val,
            'val_pred': val_pred
        }
        st.session_state.action_triggered = True

# Display results if action is triggered and data is available
data_df = st.session_state.results['data_df']
pred = st.session_state.results['pred']
prob = st.session_state.results['prob']
y_val = st.session_state.results['y_val']
val_pred = st.session_state.results['val_pred']

if st.session_state.action_triggered and not data_df.empty:
    st.write(f"Analyzed Windows: {len(data_df)}")
    st.write(f"Attacks Detected: {sum(pred) if pred is not None else 0}")

    summary_df = pd.DataFrame({
        'Window': range(1, len(data_df) + 1),
        'Packet Flow Rate': data_df.get('packet_flow_rate', [0] * len(data_df)),
        'Unique Source IPs': data_df.get('unique_source_ips', [0] * len(data_df)),
        'Prediction': ['Attack' if p == 1 else 'Normal' for p in pred] if pred is not None else ['N/A'] * len(data_df)
    })

    fig1 = px.line(summary_df, x='Window', y='Packet Flow Rate', color='Prediction',
                   title=f'Traffic Analysis - {protocol_filter}',
                   color_discrete_map={'Attack': 'red', 'Normal': 'green'})
    st.plotly_chart(fig1)

    fig2 = px.line(summary_df, x='Window', y='Unique Source IPs',
                   title=f'Unique Source IPs - {protocol_filter}',
                   labels={'Unique Source IPs': 'Count'})
    st.plotly_chart(fig2)

    if y_val is not None and val_pred is not None:
        st.subheader("Model Evaluation")
        accuracy = accuracy_score(y_val, val_pred)
        precision = precision_score(y_val, val_pred)
        recall = recall_score(y_val, val_pred)
        f1 = f1_score(y_val, val_pred)

        st.write(f"Accuracy: {accuracy:.2f}")
        st.write(f"Precision: {precision:.2f}")
        st.write(f"Recall: {recall:.2f}")
        st.write(f"F1-Score: {f1:.2f}")
    else:
        st.warning("Evaluation metrics not available.")

    # Download Analysis Results Button with Anomaly field
    analysis_df = data_df.assign(
        Anomaly=pred if pred is not None else [0] * len(data_df),  # 0 = Normal, 1 = Attack
        Prediction=['Attack' if p == 1 else 'Normal' for p in pred] if pred is not None else ['N/A'] * len(data_df),
        Attack_Probability=prob[:, 1] if prob is not None and prob.shape[1] > 1 else [0] * len(data_df)
    )
    if y_val is not None and val_pred is not None:
        eval_summary = pd.DataFrame({
            'Accuracy': [accuracy],
            'Precision': [precision],
            'Recall': [recall],
            'F1_Score': [f1]
        }, index=['Summary'])
        analysis_df = pd.concat([analysis_df, eval_summary], axis=0)

    csv = analysis_df.to_csv(index=True)
    st.download_button(
        label="Download Analysis Results",
        data=csv,
        file_name="dos_analysis_results.csv",
        mime="text/csv",
        key="download_analysis_results"
    )
else:
    # Display empty graphs when no action is triggered
    empty_df = pd.DataFrame({
        'Window': [],
        'Packet Flow Rate': [],
        'Unique Source IPs': [],
        'Prediction': []
    })
    fig1 = px.line(empty_df, x='Window', y='Packet Flow Rate', color='Prediction',
                   title=f'Traffic Analysis - {protocol_filter}',
                   color_discrete_map={'Attack': 'red', 'Normal': 'green'})
    st.plotly_chart(fig1)
    fig2 = px.line(empty_df, x='Window', y='Unique Source IPs',
                   title=f'Unique Source IPs - {protocol_filter}',
                   labels={'Unique Source IPs': 'Count'})
    st.plotly_chart(fig2)
    st.info("Upload a CSV file to enable traffic simulation and analysis.")