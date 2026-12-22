"""Small, dependency-free boundary between camera decisions and an Arduino Uno."""

from dataclasses import dataclass

FRUITS = {"apple": "a", "banana": "b", "orange": "o"}
CONDITIONS = {"good": "g", "rotten": "r"}
OFF = b"x\n"


@dataclass(frozen=True)
class Reading:
    fruit: str
    confidence: float
    condition: str | None = None
    quality_confidence: float | None = None

    def __post_init__(self):
        if self.fruit not in (*FRUITS, "others"):
            raise ValueError("Unknown fruit")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Invalid fruit confidence")
        if self.fruit == "others":
            if self.condition is not None or self.quality_confidence is not None:
                raise ValueError("Background has no freshness classification")
        elif (self.condition not in CONDITIONS or self.quality_confidence is None
              or not 0 <= self.quality_confidence <= 1):
            raise ValueError("A fruit requires a valid freshness label and confidence")

    def frame(self, threshold: float) -> bytes:
        """Low confidence on either stage clears the LEDs."""
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a threshold between zero and one")
        if (self.fruit == "others" or self.confidence < threshold
                or self.quality_confidence < threshold):
            return OFF
        return f"{FRUITS[self.fruit]},{CONDITIONS[self.condition]}\n".encode("ascii")


class StabilityFilter:
    """Require consecutive agreement before switching on a light. Clear immediately."""

    def __init__(self, frames: int):
        if frames < 1:
            raise ValueError("frames must be positive")
        self.frames = frames
        self.previous = OFF
        self.count = 0

    def push(self, frame: bytes) -> bytes:
        self.count = self.count + 1 if frame == self.previous else 1
        self.previous = frame
        return frame if self.count >= self.frames else OFF


class Controller:
    """Send transitions immediately, then a periodic heartbeat for the board watchdog."""

    def __init__(self, write, interval=0.5):
        self.write = write
        self.interval = interval
        self.last_frame = None
        self.last_time = float("-inf")

    def send(self, frame: bytes, now: float) -> None:
        if frame != self.last_frame or now - self.last_time >= self.interval:
            self.write(frame)
            self.last_frame = frame
            self.last_time = now
