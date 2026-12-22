# Arduino Uno indicator

Connect each LED in series with its own 330 Ω resistor, with the cathode going to GND.
Wire with USB disconnected. Use standard low-current indicator LEDs.

| Uno pin | LED | Fruit |
| --- | --- | --- |
| D8 | Red | Apple |
| D9 | Yellow | Banana |
| D10 | Green | Orange |

1. Open [fruit_led.ino](../arduino/fruit_led/fruit_led.ino) in Arduino IDE, choose your Uno and port, and upload.
2. Close Serial Monitor before Python opens the port.
3. Install the Python requirements and run `python main.py --demo --port COM3` with the correct port.
4. Check each colour in steady and blinking modes. The last message clears the board.
5. With both checkpoints ready, run `python main.py --camera 0 --port COM3`.

## Wire format

9600 baud, 8N1. Commands are ASCII, terminated by LF. CR is ignored.
A fruit character (`a`, `b`, `o`) is followed by a comma and a condition
(`g` for steady, `r` for blinking). `x` clears all lights.

| Example line | Effect |
| --- | --- |
| `a,g` | Red steady |
| `b,r` | Yellow blinking |
| `o,r` | Green blinking |
| `x` or malformed line | Off |

The firmware uses a non-blocking 250 ms blink half-period. Duplicate messages
refresh the two-second watchdog without restarting the blink. The Python client
sends changes immediately and refreshes stable readings every 500 ms.
If the model runs more slowly than the watchdog, the indicator can go dark.
This is intentional. A serial write alone does not verify physical LED operation.
