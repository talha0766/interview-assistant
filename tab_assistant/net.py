"""Host and port selection.

The extension tries these same ports in order (PORTS in background.js and
popup.js), so keep the lists in sync. 127.0.0.1 rather than "localhost":
on macOS, localhost can resolve to IPv6 (::1), where AirPlay Receiver
answers on port 5000 instead of this server.
"""

from __future__ import annotations

import socket

HOST = "127.0.0.1"
PORTS = range(5000, 5011)
port = PORTS[0]  # set by main.run() once a free one is found; read as net.port


def base_url() -> str:
    return f"http://{HOST}:{port}"


def port_is_free(candidate: int) -> bool:
    """Nothing answers on the port (IPv4 or IPv6) and we can bind it."""
    for family, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.3)
                if probe.connect_ex((addr, candidate)) == 0:
                    return False  # something (e.g. AirPlay) is already listening
        except OSError:
            pass  # no IPv6 on this machine, etc.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((HOST, candidate))
        return True
    except OSError:  # in use, or reserved (Windows/Hyper-V excluded ranges)
        return False


def pick_port() -> int:
    for candidate in PORTS:
        if port_is_free(candidate):
            return candidate
    raise SystemExit(f"No free port between {PORTS[0]} and {PORTS[-1]} — "
                     "close whatever is using them and try again.")
