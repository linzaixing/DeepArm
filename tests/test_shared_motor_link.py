import os
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor

import can

from arm_control.protocol import CommType, build_can_id
from arm_control.transport import ATTransport, ATTransportError
from robstride_dynamics.bus import Motor, RobstrideATSerialBus, RobstrideBus


class BufferedSerial:
    def __init__(self, data):
        self.data = bytearray(data)
        self.timeout = 0.1

    @property
    def in_waiting(self):
        return len(self.data)

    def read(self, size):
        chunk = bytes(self.data[:size])
        del self.data[:size]
        return chunk


class SharedMotorLinkTests(unittest.TestCase):
    def test_sdk_receives_binary_payload_with_embedded_line_end(self):
        adapter = RobstrideATSerialBus('fixture')
        expected = b'ab\r\ncdef'
        wire = adapter._encode_frame(can.Message(arbitration_id=0x020001ff, data=expected))
        adapter._link._serial = BufferedSerial(b'OK\r\n' + wire)
        response = adapter.recv(.02)
        self.assertEqual(None if response is None else bytes(response.data), expected)

    def test_arm_parser_rejects_non_extended_frame(self):
        from arm_control.protocol import parse_at_frame

        transport = ATTransport('fixture')
        wire = bytearray(transport.build_frame(CommType.FEEDBACK, 0xfd, b'abcdefgh', 1))
        self.assertEqual(parse_at_frame(wire[:-2])['responder_id'], 1)
        wire[5] &= ~4
        self.assertIsNone(parse_at_frame(wire[:-2]))

    @unittest.skipUnless(os.name == 'posix', 'requires a POSIX pseudo-terminal')
    def test_sdk_and_arm_cannot_open_the_same_serial_port(self):
        import pty

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        port = os.ttyname(slave)
        sdk, arm = RobstrideATSerialBus(port), ATTransport(port)
        self.addCleanup(sdk.shutdown)
        self.addCleanup(arm.close)

        sdk._open()
        with self.assertRaises(ATTransportError):
            arm.open()
        sdk.shutdown()
        arm.open()
        with self.assertRaises(OSError):
            sdk._open()
        arm.close()
        sdk._open()

    @unittest.skipUnless(os.name == 'posix', 'requires a POSIX pseudo-terminal')
    def test_both_entry_points_exchange_motor_packets_with_their_own_host_id(self):
        import pty
        from select import select

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        port = os.ttyname(slave)
        arm = ATTransport(port, read_only=True)

        def on_wire(raw_id, data):
            # Golden wire format, independently assembled in the device fixture.
            return b'AT' + struct.pack('>IB', (raw_id << 3) | 4, len(data)) + data + b'\r\n'

        def respond(host):
            request = bytearray()
            while len(request) < 17:
                self.assertTrue(select([master], [], [], 1)[0], 'adapter got no request')
                request.extend(os.read(master, 17 - len(request)))
            payload = bytes.fromhex('7fff 8000 0d0a 012c')
            # Wrong motor first verifies response matching, including a CR/LF in data.
            os.write(master, on_wire(0x02800200 | host, payload) + on_wire(0x02800100 | host, payload))
            return bytes(request)

        with ThreadPoolExecutor(1) as peer:
            with arm:
                wire = peer.submit(respond, 0xfd)
                feedback = arm.read_feedback(1)
                self.assertEqual(wire.result(), on_wire(0x1a00fd01, bytes.fromhex('00c4') + bytes(6)))
                self.assertEqual((feedback['motor_id'], feedback['torque_raw'], feedback['temperature_c']),
                                 (1, 0x0d0a, 30.0))
                with self.assertRaises(ATTransportError):
                    arm.send(CommType.ENABLE, 1)

            bus = RobstrideBus(port, {'axis': Motor(1, 'rs-01')}, interface='robstride_at')
            bus.connect()
            try:
                wire = peer.submit(respond, 0xff)
                status = bus.write_and_read_operation_frame('axis', 0., 0., 0.)
                self.assertEqual(wire.result(), on_wire(build_can_id(1, 0x7fff, 1),
                                                       bytes.fromhex('7fff 7fff 0000 0000')))
                self.assertEqual((status[0], status[3]), (0., 30.0))
            finally:
                bus.disconnect(disable_torque=False)


if __name__ == '__main__':
    unittest.main()
