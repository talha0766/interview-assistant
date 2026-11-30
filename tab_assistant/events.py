"""Server-Sent Events: every message the response window receives goes through broadcast()."""

from __future__ import annotations

import json
import queue
import threading

clients: list[queue.Queue] = []
lock = threading.Lock()


def subscribe() -> queue.Queue:
    client_q: queue.Queue[str] = queue.Queue(maxsize=500)
    with lock:
        clients.append(client_q)
    return client_q


def unsubscribe(client_q: queue.Queue) -> None:
    with lock:
        if client_q in clients:
            clients.remove(client_q)


def broadcast(data: dict) -> None:
    payload = json.dumps(data)
    with lock:
        dead = []
        for q in clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        for q in dead:
            clients.remove(q)
