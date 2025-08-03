from scapy.all import Ether, IP, TCP, UDP, ICMP, wrpcap
import random
import time

# Base timestamp
base_time = time.time()

# Packet list
packets = []

# ICMP Pings
for i in range(10):  # 10 clients
    src_ip = f"192.168.1.{10 + i}"
    for t in range(27):  # ~270 packets total
        pkt_time = base_time + random.uniform(0, 300)  # Spread over 300s
        pkt = Ether() / IP(src=src_ip, dst="192.168.1.100") / ICMP()
        pkt.time = pkt_time
        packets.append(pkt)

# TCP/HTTP Traffic
for i in range(20):  # 20 clients
    src_ip = f"192.168.1.{10 + i}"
    for t in range(18):  # ~360 packets total
        pkt_time = base_time + random.uniform(0, 300)
        if t % 3 == 0:  # SYN packet
            pkt = Ether() / IP(src=src_ip, dst="192.168.1.200") / TCP(sport=random.randint(1024, 65535), dport=80, flags="S")
        elif t % 3 == 1:  # ACK packet
            pkt = Ether() / IP(src=src_ip, dst="192.168.1.200") / TCP(sport=random.randint(1024, 65535), dport=80, flags="A")
        else:  # Data packet
            pkt = Ether() / IP(src=src_ip, dst="192.168.1.200") / TCP(sport=random.randint(1024, 65535), dport=80) / ("GET /index.html " * random.randint(10, 100))
        pkt.time = pkt_time
        packets.append(pkt)

# TCP/SMTP Traffic
for i in range(5):  # 5 clients
    src_ip = f"192.168.1.{10 + i}"
    for t in range(27):  # ~135 packets total
        pkt_time = base_time + random.uniform(0, 300)
        pkt = Ether() / IP(src=src_ip, dst="192.168.1.150") / TCP(sport=random.randint(1024, 65535), dport=25) / ("MAIL FROM: user@example.com " * random.randint(1, 10))
        pkt.time = pkt_time
        packets.append(pkt)

# UDP/DNS Traffic
for i in range(20):  # 20 clients
    src_ip = f"192.168.1.{10 + i}"
    for t in range(7):  # ~140 packets total (rounded to 135)
        pkt_time = base_time + random.uniform(0, 300)
        pkt = Ether() / IP(src=src_ip, dst="192.168.1.50") / UDP(sport=random.randint(1024, 65535), dport=53) / ("DNS QUERY" * 5)
        pkt.time = pkt_time
        packets.append(pkt)

# Sort packets by timestamp
packets.sort(key=lambda x: x.time)

# Write to PCAP file
wrpcap("enterprise_normal_traffic.pcap", packets)
print("PCAP file 'enterprise_normal_traffic.pcap' generated.")