"""An explicit port is required before any device is opened."""

import time
from contextlib import contextmanager

from .protocol import Controller, OFF


@contextmanager
def connect(port: str | None):
    if not port:
        yield Controller(lambda frame: None)
        return

    if "://" in port and port != "loop://":
        raise ValueError("Use a local serial device or loop://")
    import serial
    with serial.serial_for_url(port, baudrate=9600, timeout=1, write_timeout=1) as board:
        if not port.startswith("loop://"):
            time.sleep(2)  # The Uno may reset on opening its USB serial port.
        board.write(OFF)
        try:
            yield Controller(board.write)
        finally:
            board.write(OFF)
            board.flush()
