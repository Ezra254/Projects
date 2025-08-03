import os
from scapy.all import rdpcap, wrpcap, IP, TCP, UDP, ICMP
from scapy.utils import PcapReader  # For memory-efficient reading

def extract_packets_by_protocol(pcap_file, output_pcap, tcp_limit=100, udp_limit=100, icmp_limit=100):
    """
    Extract a specified number of TCP, UDP, and ICMP packets from a PCAP file and save them to a new PCAP file.
    
    Args:
        pcap_file (str): Path to the input PCAP file.
        output_pcap (str): Path to the output PCAP file.
        tcp_limit (int): Number of TCP packets to extract (default: 100).
        udp_limit (int): Number of UDP packets to extract (default: 100).
        icmp_limit (int): Number of ICMP packets to extract (default: 100).
    
    Returns:
        bool: True if successful, False otherwise.
    """
    # Check if the input file exists
    pcap_file = os.path.abspath(pcap_file)
    if not os.path.exists(pcap_file):
        print(f"Error: PCAP file '{pcap_file}' does not exist.")
        return False

    # Initialize counters and storage for extracted packets
    tcp_count = 0
    udp_count = 0
    icmp_count = 0
    extracted_packets = []

    # Use PcapReader for memory-efficient reading of large files
    try:
        packet_reader = PcapReader(pcap_file)
    except Exception as e:
        print(f"Error opening PCAP file '{pcap_file}': {str(e)}")
        return False

    # Process packets
    total_processed = 0
    for pkt in packet_reader:
        total_processed += 1
        if total_processed % 10000 == 0:
            print(f"Processed {total_processed} packets...", flush=True)

        # Skip packets without an IP layer
        if IP not in pkt:
            continue

        # Check for TCP
        if TCP in pkt and tcp_count < tcp_limit:
            extracted_packets.append(pkt)
            tcp_count += 1
            print(f"TCP packets collected: {tcp_count}/{tcp_limit}", flush=True)

        # Check for UDP
        elif UDP in pkt and udp_count < udp_limit:
            extracted_packets.append(pkt)
            udp_count += 1
            print(f"UDP packets collected: {udp_count}/{udp_limit}", flush=True)

        # Check for ICMP
        elif ICMP in pkt and icmp_count < icmp_limit:
            extracted_packets.append(pkt)
            icmp_count += 1
            print(f"ICMP packets collected: {icmp_count}/{icmp_limit}", flush=True)

        # Stop if we've collected all required packets
        if tcp_count >= tcp_limit and udp_count >= udp_limit and icmp_count >= icmp_limit:
            break

    packet_reader.close()

    # Check if we collected enough packets
    if tcp_count == 0 and udp_count == 0 and icmp_count == 0:
        print(f"Error: No TCP, UDP, or ICMP packets found in '{pcap_file}'.")
        return False

    # Report results
    print(f"\nExtraction Summary:")
    print(f"TCP packets: {tcp_count}/{tcp_limit}")
    print(f"UDP packets: {udp_count}/{udp_limit}")
    print(f"ICMP packets: {icmp_count}/{icmp_limit}")
    print(f"Total packets extracted: {len(extracted_packets)}")

    # Ensure output directory exists
    output_dir = os.path.dirname(output_pcap)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Write the extracted packets to a new PCAP file
    try:
        wrpcap(output_pcap, extracted_packets)
        print(f"Successfully wrote {len(extracted_packets)} packets to '{output_pcap}'.")
        return True
    except Exception as e:
        print(f"Error writing to '{output_pcap}': {str(e)}")
        return False

def main():
    # Example usage
    input_pcap = r"C:\Users\Shitote\Downloads\Live\large_file.pcap"  # Replace with your PCAP file path
    output_pcap = r"C:\Users\Shitote\Downloads\Live\extracted_packets.pcap"  # Output file path

    print(f"Starting extraction from '{input_pcap}'...")
    success = extract_packets_by_protocol(input_pcap, output_pcap, tcp_limit=100, udp_limit=100, icmp_limit=100)
    
    if success:
        print(f"Extraction complete! New PCAP file saved as '{output_pcap}'.")
    else:
        print("Extraction failed.")

if __name__ == "__main__":
    main()