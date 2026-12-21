"""Artemis Spaceship Bridge Simulator client-protocol definitions.

Field layouts follow the community reverse-engineered documentation
(Iverson et al., "Unofficial Artemis network protocol documentation",
https://artemis-nerds.github.io/protocol-docs/), which is reference [14]
of the base paper. All multi-byte values are little-endian.

Preamble (24 bytes):
    int header      = 0xDEADBEEF
    int length      = total packet length (preamble + payload)
    int origin      = 1 (server) or 2 (client)
    int padding     = 0
    int remaining   = length - 20
    int packet_type = JamCRC hash of the packet family name
For the client families used here the first payload field is an int subtype,
so (packet_type, subtype) together form the 8-byte categorical "PacketType"
described in Sec. 3 of the base paper.
"""
import struct

ARTEMIS_PORT = 2010          # default server TCP port (artemis.ini)
HEADER_MAGIC = 0xDEADBEEF
ORIGIN_SERVER = 1
ORIGIN_CLIENT = 2
MAX_PAYLOAD_LEN = 44         # longest client packet used (valueFourInts)

# Packet-family hashes (JamCRC of internal type name)
T_VALUE_INT = 0x4C821D3C
T_VALUE_FLOAT = 0x0351A5AC
T_VALUE_FOUR_INTS = 0x69CC01D9
T_SERVER_HEARTBEAT = 0xF5821226
T_OBJECT_BIT_STREAM = 0x80803DF9

# valueInt subtypes
INT_HELM_SET_WARP = 0x00
INT_SET_MAIN_SCREEN = 0x01
INT_SET_WEAPONS_TARGET = 0x02
INT_TOGGLE_AUTO_BEAMS = 0x03
INT_TOGGLE_SHIELDS = 0x04
INT_HELM_REQUEST_DOCK = 0x07
INT_FIRE_TUBE = 0x08
INT_UNLOAD_TUBE = 0x09
INT_TOGGLE_RED_ALERT = 0x0A
INT_SET_BEAM_FREQ = 0x0B
INT_SCI_SELECT = 0x10
INT_CAPTAIN_SELECT = 0x11
INT_SCI_SCAN = 0x13
INT_KEYSTROKE = 0x14
INT_BUTTON_CLICK = 0x15
INT_HELM_TOGGLE_REVERSE = 0x19
INT_CLIMB_DIVE = 0x1D
INT_CLIENT_HEARTBEAT = 0x24

# valueFloat subtypes
FLT_HELM_SET_IMPULSE = 0x00
FLT_HELM_SET_STEERING = 0x01
FLT_HELM_SET_PITCH = 0x02
FLT_ENG_SET_ENERGY = 0x04

# valueFourInts subtypes
FOUR_ENG_SET_COOLANT = 0x00
FOUR_LOAD_TUBE = 0x02
FOUR_CONVERT_TORPEDO = 0x03
FOUR_ENG_SEND_DAMCON = 0x04

# Target events (Table 1 of the base paper). Index 0 is "no event".
EVENTS = [
    "No Event",
    "Slow Speed",
    "Fast Speed",
    "Start Warp",
    "Stop Warp",
    "Steer Left",
    "Steer Right",
    "Load Torpedo",
    "Fire Torpedo",
]
EVENT_NAMES = EVENTS[1:]
N_EVENTS = len(EVENT_NAMES)
EVENT_ID = {name: i for i, name in enumerate(EVENTS)}

# Average instance rates (events / minute) reported in Table 1 of the paper.
PAPER_INSTANCE_RATES = {
    "Slow Speed": 2.4,
    "Fast Speed": 2.3,
    "Start Warp": 94.5,
    "Stop Warp": 8.1,
    "Steer Left": 24.9,
    "Steer Right": 26.3,
    "Load Torpedo": 1.2,
    "Fire Torpedo": 1.1,
}


def _preamble(packet_type, payload_len, origin=ORIGIN_CLIENT):
    length = 24 + payload_len
    return struct.pack("<6I", HEADER_MAGIC, length, origin, 0, length - 20, packet_type)


def value_int(subtype, *ints):
    body = struct.pack("<I", subtype) + b"".join(struct.pack("<i", v) for v in ints)
    return _preamble(T_VALUE_INT, len(body)) + body


def value_float(subtype, value, *extra_ints):
    body = struct.pack("<If", subtype, value) + b"".join(struct.pack("<i", v) for v in extra_ints)
    return _preamble(T_VALUE_FLOAT, len(body)) + body


def value_four_ints(subtype, a, b, c, d):
    body = struct.pack("<I4i", subtype, a, b, c, d)
    return _preamble(T_VALUE_FOUR_INTS, len(body)) + body


def value_four_float_first(subtype, f, pad=b"\x00" * 12):
    body = struct.pack("<If", subtype, f) + pad
    return _preamble(T_VALUE_FOUR_INTS, len(body)) + body


def server_packet(packet_type, body=b""):
    return _preamble(packet_type, len(body), origin=ORIGIN_SERVER) + body


def event_from_fields(packet_type, subtype, value):
    """Map a decoded client packet to its Table-1 event label (or 'No Event').

    `value` is the first field after the subtype (float or int as appropriate).
    """
    if packet_type == T_VALUE_FLOAT:
        if subtype == FLT_HELM_SET_IMPULSE:
            return "Slow Speed" if value < 0.5 else "Fast Speed"
        if subtype == FLT_HELM_SET_STEERING:
            if value < 0.5:
                return "Steer Left"
            if value > 0.5:
                return "Steer Right"
            return "No Event"
    elif packet_type == T_VALUE_INT:
        if subtype == INT_HELM_SET_WARP:
            return "Start Warp" if value > 0 else "Stop Warp"
        if subtype == INT_FIRE_TUBE:
            return "Fire Torpedo"
    elif packet_type == T_VALUE_FOUR_INTS:
        if subtype == FOUR_LOAD_TUBE:
            return "Load Torpedo"
    return "No Event"
