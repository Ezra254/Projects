import pandas as pd
import numpy as np
import random
import os
import sys
import csv

# Ensure output is unbuffered for immediate printing
sys.stdout.reconfigure(line_buffering=True)

def generate_packet_data(output_file, num_packets=1000, seed=None):
    """
    Generate synthetic packet data for DoS detection.
    Args:
        output_file (str): Path to save the CSV file.
        num_packets (int): Number of packets to generate.
        seed (int): Random seed for reproducibility.
    """
    print(f"Starting packet data generation with {num_packets} packets...", flush=True)
    
    # Set random seed for reproducibility
    if seed is not None:
        print(f"Setting random seed to {seed}", flush=True)
        np.random.seed(seed)
        random.seed(seed)

    # Randomly determine the number of attack packets (between 30% and 70% of total packets)
    num_attack_packets = np.random.randint(int(num_packets * 0.3), int(num_packets * 0.7))
    num_normal_packets = num_packets - num_attack_packets
    print(f"Generating {num_normal_packets} normal packets and {num_attack_packets} attack packets.", flush=True)

    # Generate timestamps with normal and attack traffic
    print("Generating timestamps...", flush=True)
    normal_intervals = np.random.exponential(0.3, num_normal_packets)
    attack_intervals = np.random.exponential(0.2, num_attack_packets)
    intervals = np.concatenate([normal_intervals, attack_intervals])
    
    # Shuffle the intervals to mix normal and attack traffic
    np.random.shuffle(intervals)
    timestamps = np.cumsum(intervals)
    print(f"Generated {len(timestamps)} timestamps.", flush=True)

    # Generate packet data
    print("Generating packet data...", flush=True)
    packets = []
    attack_indices = set(np.random.choice(num_packets, num_attack_packets, replace=False))
    
    for i in range(num_packets):
        if i in attack_indices:
            # Attack traffic (simulate distributed attack from multiple IPs)
            attack_ip = f"172.16.1.{random.randint(10, 20)}"  # Multiple attack IPs
            packet = {
                'time': timestamps[i],
                'source IP': attack_ip,
                'destination IP': "192.168.1.100",
                'packet length': max(20, int(np.random.normal(65, 20))),  # Closer to normal traffic
                'information': random.choice(["TCP SYN", "UDP Flood"]),
                'label': 1
            }
        else:
            # Normal traffic
            packet = {
                'time': timestamps[i],
                'source IP': f"192.168.1.{random.randint(1, 255)}",
                'destination IP': "192.168.1.100",
                'packet length': max(20, int(np.random.normal(60, 15))),  # Increased variance
                'information': random.choice(["TCP", "UDP", "ICMP"]),
                'label': 0
            }
        packets.append(packet)
    
    print(f"Generated {len(packets)} packets.", flush=True)

    # Create DataFrame and save to CSV
    print("Creating DataFrame...", flush=True)
    df = pd.DataFrame(packets)
    print(f"DataFrame created with shape: {df.shape}", flush=True)
    print("First few rows of DataFrame:", flush=True)
    print(df.head(), flush=True)

    print(f"Saving DataFrame to {output_file}...", flush=True)
    try:
        df.to_csv(output_file, index=False, quoting=csv.QUOTE_NONNUMERIC)
        print(f"Successfully saved DataFrame to {output_file}", flush=True)
    except Exception as e:
        print(f"Error saving DataFrame to {output_file}: {str(e)}", flush=True)
        raise

if __name__ == "__main__":
    print("Starting generate_packet_data.py...", flush=True)
    try:
        # Determine the project root directory (the directory containing this script)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        print(f"Script directory: {script_dir}", flush=True)
        
        # The project root is the parent directory of the script
        project_dir = script_dir
        print(f"Project directory set to: {project_dir}", flush=True)
        
        # Define the store directory as a subfolder of the project root
        store_dir = os.path.join(project_dir, "store")
        print(f"Store directory set to: {store_dir}", flush=True)
        
        # Create the store directory if it doesn't exist
        print(f"Checking if store directory exists: {store_dir}", flush=True)
        if not os.path.exists(store_dir):
            print(f"Store directory does not exist. Creating it...", flush=True)
            os.makedirs(store_dir)
            print(f"Created directory: {store_dir}", flush=True)
        else:
            print(f"Store directory already exists: {store_dir}", flush=True)
        
        # Define the output file path in the store directory
        output_file = os.path.join(store_dir, "packet_data.csv")
        print(f"Output file path set to: {output_file}", flush=True)
        
        # Use a different seed each time to create different datasets
        seed = random.randint(0, 10000)
        print(f"Using seed: {seed}", flush=True)
        generate_packet_data(output_file, seed=seed)
        print(f"Generated packet data saved to: {output_file}", flush=True)
    except Exception as e:
        print(f"An error occurred in main: {str(e)}", flush=True)
        sys.exit(1)