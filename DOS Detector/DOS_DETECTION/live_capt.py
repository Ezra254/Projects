import os
import sys
import csv
from scapy.all import rdpcap, IP, TCP, UDP
from collections import defaultdict
import time

def infer_label(packet, src_ip_counts, current_time, time_window=1.0, packet_rate_threshold=1000):
    """
    Infer a label for the packet based on simple heuristics.
    Args:
        packet: Scapy packet object.
        src_ip_counts (dict): Dictionary tracking packet counts per source IP.
        current_time (float): Current packet timestamp.
        time_window (float): Time window for calculating packet rate (seconds).
        packet_rate_threshold (int): Threshold for packet rate to label as attack.
    Returns:
        int: 0 (normal) or 1 (attack).
    """
    if IP not in packet:
        return 0
    src_ip = packet[IP].src
    # Track packet timestamps for this source IP
    if src_ip not in src_ip_counts:
        src_ip_counts[src_ip] = []
    src_ip_counts[src_ip].append(current_time)
    # Remove timestamps outside the time window
    src_ip_counts[src_ip] = [t for t in src_ip_counts[src_ip] if current_time - t <= time_window]
    # Calculate packet rate (packets per second)
    packet_rate = len(src_ip_counts[src_ip]) / time_window
    # Label as attack if packet rate exceeds threshold
    if packet_rate > packet_rate_threshold:
        return 1
    # Additional heuristic: TCP SYN without ACK (potential SYN flood)
    if TCP in packet and packet[TCP].flags & 0x02 and not packet[TCP].flags & 0x10:
        return 1
    return 0

def convert_pcap_to_csv(pcap_file, output_csv):
    """
    Convert a PCAP file to a CSV file in the format expected by train_dos_model.py.
    Args:
        pcap_file (str): Path to the input PCAP file.
        output_csv (str): Path to the output CSV file.
    """
    # Check if the input file exists
    pcap_file = os.path.abspath(pcap_file)
    if not os.path.exists(pcap_file):
        print(f"Error: PCAP file '{pcap_file}' does not exist.")
        sys.exit(1)

    # Read the PCAP file
    try:
        packets = rdpcap(pcap_file)
    except Exception as e:
        print(f"Error reading PCAP file: {str(e)}")
        sys.exit(1)

    if not packets:
        print("Error: No packets found in the PCAP file.")
        sys.exit(1)

    # Get the timestamp of the first packet to calculate relative time
    start_time = packets[0].time

    # Track packet counts per source IP for label inference
    src_ip_counts = defaultdict(list)

    # Prepare the CSV data
    csv_data = []
    header = ["time", "source IP", "destination IP", "packet length", "information", "label"]
    csv_data.append(header)

    # Process each packet
    for pkt in packets:
        # Skip packets without an IP layer
        if IP not in pkt:
            continue

        # Extract required fields
        relative_time = pkt.time - start_time
        src_ip = pkt[IP].src
        dst_ip = pkt[IP].dst
        pkt_len = len(pkt)

        # Determine protocol and additional information
        info = "Unknown"
        if TCP in pkt:
            info = "TCP"
            if pkt[TCP].flags & 0x02:  # SYN flag
                info = "TCP SYN"
        elif UDP in pkt:
            info = "UDP"
        elif pkt[IP].proto == 1:  # ICMP
            info = "ICMP"

        # Infer label
        label = infer_label(pkt, src_ip_counts, pkt.time, time_window=1.0, packet_rate_threshold=1000)

        # Add the row to CSV data
        row = [f"{relative_time:.6f}", src_ip, dst_ip, str(pkt_len), info, str(label)]
        csv_data.append(row)

    # Ensure the output directory exists
    output_dir = os.path.dirname(output_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Write to CSV file
    try:
        with open(output_csv, 'w', newline='') as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerows(csv_data)
        print(f"Successfully wrote CSV file to '{output_csv}' with {len(csv_data)-1} packets.")
    except Exception as e:
        print(f"Error writing CSV file: {str(e)}")
        sys.exit(1)

def main():
    # Check command-line arguments
    if len(sys.argv) != 2:
        print("Usage: python generate_csv_from_pcap.py <input_pcap_file>")
        sys.exit(1)

    pcap_file = sys.argv[1]

    # Determine the project root directory (same as train_dos_model.py)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = script_dir
    store_dir = os.path.join(project_dir, "store")

    # Generate a unique CSV filename based on timestamp
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_csv = os.path.join(store_dir, f"packet_data_{timestamp}.csv")

    # Convert the PCAP to CSV
    convert_pcap_to_csv(pcap_file, output_csv)
    print(f"CSV file has been saved to '{output_csv}' and will be picked up by train_dos_model.py.")

if __name__ == "__main__":
    main()