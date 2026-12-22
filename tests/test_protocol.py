import unittest
from importlib.util import find_spec

from src.protocol import Controller, OFF, Reading, StabilityFilter
from src.serial_led import connect


class ProtocolTests(unittest.TestCase):
    def test_all_led_commands(self):
        for fruit, symbol in zip(("apple", "banana", "orange"), "abo"):
            for state, code in zip(("good", "rotten"), "gr"):
                with self.subTest(fruit=fruit, state=state):
                    self.assertEqual(Reading(fruit, .9, state, .8).frame(.8),
                                     f"{symbol},{code}\n".encode())

    def test_background(self):
        self.assertEqual(Reading("others", 1).frame(.7), OFF)

    def test_low_scores_clear(self):
        self.assertEqual(Reading("apple", .5, "good", 1).frame(.7), OFF)
        self.assertEqual(Reading("apple", 1, "good", .6).frame(.7), OFF)

    def test_invalid_labels_and_scores(self):
        for args in [("pear", 1), ("apple", 1), ("orange", .9, "old", .9),
                     ("others", 1, "rotten", 1), ("others", float("nan"))]:
            with self.assertRaises(ValueError):
                Reading(*args)

    def test_transition_and_reset(self):
        gate = StabilityFilter(2)
        a, b = b"a,g\n", b"b,r\n"
        self.assertEqual([gate.push(v) for v in (a, a, b, b, OFF, b)],
                         [OFF, a, OFF, b, OFF, OFF])

    def test_heartbeat(self):
        out = []
        device = Controller(out.append)
        for t in (0, .1, .4, .5):
            device.send(b"a,r\n", t)
        device.send(OFF, .51)
        self.assertEqual(out, [b"a,r\n", b"a,r\n", OFF])

    def test_reject_nonlocal_port(self):
        with self.assertRaises(ValueError):
            with connect("socket://example.org:5000"):
                self.fail("Unexpected connection")

    @unittest.skipUnless(find_spec("serial"), "install pyserial for loopback")
    def test_serial_loopback(self):
        with connect("loop://") as device:
            port = device.write.__self__
            device.send(b"o,g\n", 0)
            self.assertEqual(port.readline(), OFF)
            self.assertEqual(port.readline(), b"o,g\n")
        self.assertFalse(port.is_open)
