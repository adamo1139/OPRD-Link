import socket
import unittest
from unittest.mock import patch

from rig_ports import check_ports


class RigPortsTest(unittest.TestCase):
    def listener(self):
        sock = self.enterContext(socket.socket())
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        return sock, sock.getsockname()[1]

    def test_fit_ignores_teacher(self):
        _, teacher = self.listener()
        sock, sg = self.listener()
        sock.close()
        check_ports("fit", sg, teacher, timeout=0)
        with self.assertRaisesRegex(SystemExit, f"{teacher}.*LINK_TEACHER_PORT"):
            check_ports("train", sg, teacher, timeout=0)

    def test_busy_sglang_then_release(self):
        sock, sg = self.listener()
        with self.assertRaisesRegex(SystemExit, f"{sg}.*LINK_SG_PORT"):
            check_ports("fit", sg, sg, timeout=0)
        with patch("rig_ports.time.sleep", side_effect=lambda _: sock.close()):
            check_ports("fit", sg, sg)

    def test_duplicate_ports(self):
        with self.assertRaises(ValueError):
            check_ports("train", 30400, 30400)

    def test_restart_after_connection(self):
        sock, sg = self.listener()
        with socket.create_connection(sock.getsockname(), timeout=2) as client:
            conn, _ = sock.accept()
            conn.close()
            self.assertEqual(client.recv(1), b"")
        sock.close()
        check_ports("fit", sg, None, timeout=0)
