"""Scapy dissector for the Artemis client protocol and event-log generation.

Mirrors Sec. 3 of the base paper: "we developed an Artemis protocol dissector
using Scapy from reverse-engineered documentation" to produce an accurate event
log for the 8 target events of Table 1.

Usage:  python -m src.dissector          (writes data/raw/event_log.csv)
"""
import csv

from scapy.all import IP, TCP, PcapReader, Raw
from scapy.fields import Field, LEIntField, LESignedIntField, XLEIntField
from scapy.packet import Packet, bind_layers

from . import artemis_protocol as ap
from . import config as C


class LEFloatField(Field):
    """Little-endian IEEE-754 binary32 (scapy's IEEEFloatField is big-endian only)."""

    def __init__(self, name, default):
        super().__init__(name, default, "<f")


class ArtemisPreamble(Packet):
    name = "Artemis"
    fields_desc = [
        XLEIntField("header", ap.HEADER_MAGIC),
        LEIntField("length", 24),
        LEIntField("origin", ap.ORIGIN_CLIENT),
        LEIntField("padding", 0),
        LEIntField("remaining", 4),
        XLEIntField("packet_type", 0),
    ]


class ValueInt(Packet):
    name = "Artemis valueInt"
    fields_desc = [LEIntField("subtype", 0), LESignedIntField("value", 0)]


class ValueFloat(Packet):
    name = "Artemis valueFloat"
    fields_desc = [LEIntField("subtype", 0), LEFloatField("value", 0.0)]


class ValueFourInts(Packet):
    name = "Artemis valueFourInts"
    fields_desc = [LEIntField("subtype", 0), LESignedIntField("value", 0),
                   LESignedIntField("arg2", 0), LESignedIntField("arg3", 0), LESignedIntField("arg4", 0)]


bind_layers(TCP, ArtemisPreamble, dport=ap.ARTEMIS_PORT)
bind_layers(ArtemisPreamble, ValueInt, packet_type=ap.T_VALUE_INT)
bind_layers(ArtemisPreamble, ValueFloat, packet_type=ap.T_VALUE_FLOAT)
bind_layers(ArtemisPreamble, ValueFourInts, packet_type=ap.T_VALUE_FOUR_INTS)


def label_packet(pkt):
    """Return the Table-1 event for a dissected client packet."""
    if ArtemisPreamble not in pkt:
        return None
    a = pkt[ArtemisPreamble]
    if a.header != ap.HEADER_MAGIC or a.origin != ap.ORIGIN_CLIENT:
        return None
    for layer in (ValueInt, ValueFloat, ValueFourInts):
        if layer in pkt:
            body = pkt[layer]
            # remaining = 4 (type) + payload; the value field exists only if payload >= 8 bytes
            value = body.value if a.remaining >= 12 else 0
            return ap.event_from_fields(a.packet_type, body.subtype, value)
    return "No Event"


def iter_client_packets(pcap_path=C.PCAP_PATH, port=ap.ARTEMIS_PORT):
    """Yield (timestamp, scapy packet) for client->server packets (destination-port filter)."""
    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            if IP in pkt and TCP in pkt and pkt[TCP].dport == port:
                yield float(pkt.time), pkt


def main():
    rows = []
    n = 0
    for ts, pkt in iter_client_packets():
        n += 1
        ev = label_packet(pkt)
        if ev and ev != "No Event":
            rows.append((ts, ev))
    with open(C.EVENT_LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "event"])
        w.writerows((f"{t:.6f}", e) for t, e in rows)
    print(f"Dissected {n} client packets -> {len(rows)} events written to {C.EVENT_LOG_PATH}")


if __name__ == "__main__":
    main()
