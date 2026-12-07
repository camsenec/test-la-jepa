"""Tiny request/response protocol between Isaac (client) and a policy server in another venv.

Each message is a 4-byte big-endian length followed by an ``np.savez`` archive (loaded with allow_pickle=False, so
only plain arrays and strings cross the socket). Used by scripts/eval_cube_policy.py and tools/serve_lerobot_policy.py.
"""

from __future__ import annotations

import io
import socket
import struct

import numpy as np


def send_msg(sock: socket.socket, **arrays) -> None:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    data = buf.getvalue()
    sock.sendall(struct.pack(">I", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    while n:
        c = sock.recv(min(n, 1 << 20))
        if not c:
            raise ConnectionError("socket closed")
        chunks.append(c)
        n -= len(c)
    return b"".join(chunks)


def recv_msg(sock: socket.socket) -> dict:
    (n,) = struct.unpack(">I", _recv_exact(sock, 4))
    with np.load(io.BytesIO(_recv_exact(sock, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class PolicyClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, timeout: float = 120.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def info(self) -> dict:
        send_msg(self.sock, cmd="info")
        return {k: v.tolist() for k, v in recv_msg(self.sock).items()}

    def reset(self) -> None:
        send_msg(self.sock, cmd="reset")
        recv_msg(self.sock)

    def act(self, fixed: np.ndarray, wrist: np.ndarray, state: np.ndarray, task: str) -> tuple[np.ndarray, float]:
        """Images uint8 HxWx3 at camera resolution, state float32[7]. Returns (action float32[7], server ms)."""
        send_msg(self.sock, cmd="act", fixed=fixed, wrist=wrist, state=state.astype(np.float32), task=task)
        r = recv_msg(self.sock)
        return r["action"].astype(np.float32), float(r["ms"])

    def close(self) -> None:
        try:
            send_msg(self.sock, cmd="bye")
        finally:
            self.sock.close()
