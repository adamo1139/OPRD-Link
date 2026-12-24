"""Check only the loopback listeners required by this rig phase."""

import errno
import socket
import sys
import time
from contextlib import ExitStack


def check_ports(mode, sg_port, teacher_port, timeout=20):
    ports = {"LINK_SG_PORT": int(sg_port)}
    if mode == "train":
        ports["LINK_TEACHER_PORT"] = int(teacher_port)
        if len(set(ports.values())) != 2:
            raise ValueError("LINK_SG_PORT i LINK_TEACHER_PORT muszą być różne")
    deadline = time.monotonic() + timeout
    warned = set()
    while True:
        try:
            with ExitStack() as stack:
                for name, port in ports.items():
                    if not 1 <= port <= 65535:
                        raise ValueError(f"{name} poza zakresem 1–65535")
                    sock = stack.enter_context(socket.socket())
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", port))
                    sock.listen()
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SystemExit(f"Port 127.0.0.1:{port} zajęty. Ustaw inny {name}.") from None
            if name not in warned:
                print(f"{name}={port} zajęty, czekam na zwolnienie portu…", file=sys.stderr)
                warned.add(name)
            time.sleep(min(0.5, remaining))


if __name__ == "__main__":
    check_ports(*sys.argv[1:])
