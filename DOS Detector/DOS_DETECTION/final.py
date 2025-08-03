import os
import sys
import csv
from scapy.all import rdpcap, IP, TCP, UDP
from collections import defaultdict
import time
import random
from scapy.utils import PcapReader  # For reading PCAP files in chunks

def infer_label(packet, src_ip_counts, current_time, time_window=1.0, network_type="enterprise"):
    """
    Infer a label for the packet based on heuristics for different DoS attacks and network types.
    
    Args:
        packet: Scapy packet object.
        src_ip_counts (dict): Dictionary tracking packet counts per source IP.
        current_time (float): Current packet timestamp.
        time_window (float): Time window for calculating packet rate (seconds).
        network_type (str): Type of network ("home", "enterprise", "cloud").
    
    Returns:
        tuple: (label, reasons) where label is 0 (normal) or 1 (attack), and reasons is a list of attack reasons.
    """
    if IP not in packet:
        return 0, []
    src_ip = packet[IP].src

    # Track packet timestamps for this source IP
    if src_ip not in src_ip_counts:
        src_ip_counts[src_ip] = []
    src_ip_counts[src_ip].append(current_time)
    src_ip_counts[src_ip] = [t for t in src_ip_counts[src_ip] if current_time - t <= time_window]

    # Calculate packet rate (packets per second)
    packet_rate = len(src_ip_counts[src_ip]) / time_window

    # Define thresholds based on network type
    if network_type == "home":
        packet_rate_threshold = 100
        syn_to_ack_threshold = 5
        http_request_threshold = 20
        normal_traffic_prob = 0.7
    elif network_type == "enterprise":
        packet_rate_threshold = 1000
        syn_to_ack_threshold = 10
        http_request_threshold = 50
        normal_traffic_prob = 0.5
    else:  # cloud
        packet_rate_threshold = 5000
        syn_to_ack_threshold = 15
        http_request_threshold = 100
        normal_traffic_prob = 0.3

    # Heuristics for different attack types
    label = 0
    attack_reasons = []
    
    if packet_rate > packet_rate_threshold:
        attack_reasons.append("Volume-based attack (high packet rate)")
        label = 1
    if TCP in packet:
        if packet[TCP].flags & 0x02 and not packet[TCP].flags & 0x10:  # SYN without ACK
            syn_count = sum(1 for t in src_ip_counts[src_ip] if TCP in packet and packet[TCP].flags & 0x02)
            ack_count = sum(1 for t in src_ip_counts[src_ip] if TCP in packet and packet[TCP].flags & 0x10)
            syn_to_ack_ratio = syn_count / ack_count if ack_count > 0 else float('inf')
            if syn_to_ack_ratio > syn_to_ack_threshold:
                attack_reasons.append("SYN flood (high SYN-to-ACK ratio)")
                label = 1
        if packet[TCP].dport == 80 or packet[TCP].sport == 80:
            http_requests = sum(1 for t in src_ip_counts[src_ip] if (TCP in packet and (packet[TCP].dport == 80 or packet[TCP].sport == 80)))
            http_rate = http_requests / time_window
            if http_rate > http_request_threshold:
                attack_reasons.append("HTTP flood (high HTTP request rate)")
                label = 1
            if len(packet) < 100 and (packet[TCP].dport == 80 or packet[TCP].sport == 80):
                attack_reasons.append("Slowloris (small HTTP packets)")
                label = 1
    if UDP in packet:
        if packet_rate > packet_rate_threshold:
            attack_reasons.append("UDP flood (high packet rate)")
            label = 1
    if packet[IP].proto == 1:  # ICMP
        if packet_rate > packet_rate_threshold:
            attack_reasons.append("ICMP flood (e.g., Smurf attack)")
            label = 1

    # Simulate normal traffic by occasionally labeling high-traffic packets as normal
    if label == 1 and random.random() < normal_traffic_prob:
        label = 0
        attack_reasons = []

    return label, attack_reasons

def get_packet_protocol(packet):
    """
    Determine the protocol of the packet (TCP, UDP, ICMP, or Unknown).
    
    Args:
        packet: Scapy packet object.
    
    Returns:
        str: Protocol name ('tcp', 'udp', 'icmp', or 'unknown').
    """
    if IP not in packet:
        return "unknown"
    if TCP in packet:
        return "tcp"
    elif UDP in packet:
        return "udp"
    elif packet[IP].proto == 1:  # ICMP
        return "icmp"
    else:
        return "unknown"

def convert_pcap_to_csv(pcap_file, output_dir, network_type="enterprise", protocol_filter=None):
    """
    Convert a PCAP file to CSV file(s) with inferred labels for DoS attacks, optionally grouping by protocol.
    
    Args:
        pcap_file (str): Path to the input PCAP file.
        output_dir (str): Directory to store the output CSV file(s).
        network_type (str): Type of network ("home", "enterprise", "cloud").
        protocol_filter (str): Protocol to filter ('tcp', 'udp', 'icmp', or None for all).
    
    Returns:
        bool: True if successful, False otherwise.
    """
    # Check if the input file exists
    pcap_file = os.path.abspath(pcap_file)
    if not os.path.exists(pcap_file):
        print(f"Error: PCAP file '{pcap_file}' does not exist.")
        return False

    # Ensure the output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Use PcapReader to read packets in chunks (memory-efficient)
    try:
        packet_reader = PcapReader(pcap_file)
    except Exception as e:
        print(f"Error opening PCAP file '{pcap_file}': {str(e)}")
        return False

    # Get the timestamp of the first packet to calculate relative time
    first_packet = next(packet_reader, None)
    if first_packet is None:
        print(f"Error: No packets found in the PCAP file '{pcap_file}'.")
        packet_reader.close()
        return False
    start_time = first_packet.time
    packet_reader.close()  # Close and reopen to reset the iterator
    packet_reader = PcapReader(pcap_file)

    # Track packet counts per source IP for label inference
    src_ip_counts = defaultdict(list)

    # Prepare CSV data, grouped by protocol if specified
    if protocol_filter:
        csv_data = {protocol_filter: []}
        csv_data[protocol_filter].append(["time", "source IP", "destination IP", "packet length", "information", "label"])
        label_counts = {protocol_filter: {0: 0, 1: 0}}
        attack_reasons_summary = {protocol_filter: defaultdict(int)}
    else:
        csv_data = {
            "tcp": [["time", "source IP", "destination IP", "packet length", "information", "label"]],
            "udp": [["time", "source IP", "destination IP", "packet length", "information", "label"]],
            "icmp": [["time", "source IP", "destination IP", "packet length", "information", "label"]],
            "all": [["time", "source IP", "destination IP", "packet length", "information", "label"]]
        }
        label_counts = {
            "tcp": {0: 0, 1: 0},
            "udp": {0: 0, 1: 0},
            "icmp": {0: 0, 1: 0},
            "all": {0: 0, 1: 0}
        }
        attack_reasons_summary = {
            "tcp": defaultdict(int),
            "udp": defaultdict(int),
            "icmp": defaultdict(int),
            "all": defaultdict(int)
        }

    # Process packets in chunks
    packet_count = 0
    for pkt in packet_reader:
        if IP not in pkt:
            continue

        # Extract required fields
        relative_time = pkt.time - start_time
        src_ip = pkt[IP].src
        dst_ip = pkt[IP].dst
        pkt_len = len(pkt)

        # Determine protocol and additional information
        protocol = get_packet_protocol(pkt)
        info = "Unknown"
        if protocol == "tcp":
            info = "TCP"
            if TCP in pkt and pkt[TCP].flags & 0x02:  # SYN flag
                info = "TCP SYN"
            if TCP in pkt and (pkt[TCP].dport == 80 or pkt[TCP].sport == 80):
                info = "HTTP"
        elif protocol == "udp":
            info = "UDP"
        elif protocol == "icmp":
            info = "ICMP"

        # Infer label based on network type and attack heuristics
        label, reasons = infer_label(pkt, src_ip_counts, pkt.time, time_window=1.0, network_type=network_type)

        # Prepare the row
        row = [f"{relative_time:.6f}", src_ip, dst_ip, str(pkt_len), info, str(label)]

        # Add the row to the appropriate CSV data
        if protocol_filter:
            if protocol == protocol_filter:
                csv_data[protocol_filter].append(row)
                label_counts[protocol_filter][label] += 1
                for reason in reasons:
                    attack_reasons_summary[protocol_filter][reason] += 1
        else:
            # Add to protocol-specific CSV data
            if protocol in csv_data:
                csv_data[protocol].append(row)
                label_counts[protocol][label] += 1
                for reason in reasons:
                    attack_reasons_summary[protocol][reason] += 1
            # Always add to the "all" CSV data
            csv_data["all"].append(row)
            label_counts["all"][label] += 1
            for reason in reasons:
                attack_reasons_summary["all"][reason] += 1

        packet_count += 1
        if packet_count % 10000 == 0:
            print(f"Processed {packet_count} packets...", flush=True)

    packet_reader.close()

    if packet_count == 0:
        print(f"Error: No valid packets found in the PCAP file '{pcap_file}'.")
        return False

    # Generate output CSV filename(s)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(os.path.basename(pcap_file))[0]

    # Write CSV files
    success = True
    if protocol_filter:
        output_csv = os.path.join(output_dir, f"packet_data_{protocol_filter}_{base_name}_{timestamp}.csv")
        try:
            with open(output_csv, 'w', newline='') as f:
                writer = csv.writer(f, quoting=csv.QUOTE_ALL)
                writer.writerows(csv_data[protocol_filter])
            print(f"Successfully wrote CSV file to '{output_csv}' with {len(csv_data[protocol_filter])-1} packets.")
            print(f"Label distribution for {protocol_filter}: Normal={label_counts[protocol_filter][0]}, Attack={label_counts[protocol_filter][1]}")
            print(f"Attack reasons summary for {protocol_filter}:")
            for reason, count in attack_reasons_summary[protocol_filter].items():
                print(f"  {reason}: {count}")
        except Exception as e:
            print(f"Error writing CSV file '{output_csv}': {str(e)}")
            success = False
    else:
        for protocol, data in csv_data.items():
            if len(data) <= 1:  # Only the header, no data
                continue
            output_csv = os.path.join(output_dir, f"packet_data_{protocol}_{base_name}_{timestamp}.csv")
            try:
                with open(output_csv, 'w', newline='') as f:
                    writer = csv.writer(f, quoting=csv.QUOTE_ALL)
                    writer.writerows(data)
                print(f"Successfully wrote CSV file to '{output_csv}' with {len(data)-1} packets.")
                print(f"Label distribution for {protocol}: Normal={label_counts[protocol][0]}, Attack={label_counts[protocol][1]}")
                print(f"Attack reasons summary for {protocol}:")
                for reason, count in attack_reasons_summary[protocol].items():
                    print(f"  {reason}: {count}")
            except Exception as e:
                print(f"Error writing CSV file '{output_csv}': {str(e)}")
                success = False

    return success

def main():
    # Check command-line arguments
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("Usage: python generate_csv_from_pcap.py <network_type> [<protocol>]")
        print("network_type: 'home', 'enterprise', or 'cloud'")
        print("protocol: 'tcp', 'udp', 'icmp' (optional, if not specified, generates CSVs for all protocols)")
        sys.exit(1)

    network_type = sys.argv[1].lower()
    if network_type not in ["home", "enterprise", "cloud"]:
        print("Error: network_type must be 'home', 'enterprise', or 'cloud'")
        sys.exit(1)

    protocol_filter = None
    if len(sys.argv) == 3:
        protocol_filter = sys.argv[2].lower()
        if protocol_filter not in ["tcp", "udp", "icmp"]:
            print("Error: protocol must be 'tcp', 'udp', or 'icmp'")
            sys.exit(1)

    # Define the directory containing Wireshark PCAP files
    pcap_dir = r"C:\Users\Shitote\Downloads\Live"

    # Check if the directory exists
    if not os.path.exists(pcap_dir):
        print(f"Error: Directory '{pcap_dir}' does not exist.")
        sys.exit(1)

    # Determine the project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = script_dir
    store_dir = os.path.join(project_dir, "store")

    # Find all PCAP files in the specified directory
    pcap_files = [f for f in os.listdir(pcap_dir) if f.lower().endswith(('.pcap', '.pcapng'))]
    if not pcap_files:
        print(f"No PCAP files found in directory '{pcap_dir}'.")
        sys.exit(1)

    print(f"Found {len(pcap_files)} PCAP files in '{pcap_dir}': {pcap_files}")

    # Process each PCAP file
    for pcap_file in pcap_files:
        pcap_path = os.path.join(pcap_dir, pcap_file)
        print(f"Processing PCAP file: {pcap_path}")
        success = convert_pcap_to_csv(pcap_path, store_dir, network_type, protocol_filter)
        if success:
            print(f"CSV file(s) have been saved to '{store_dir}' and will be picked up by train_dos_model.py.")
        else:
            print(f"Failed to process PCAP file '{pcap_path}'.")

if __name__ == "__main__":
    main()