// Arduino Uno. Each LED needs its own series resistor. See docs/hardware.md.
const byte LEDS[] = {8, 9, 10};
const unsigned long WATCHDOG_MS = 2000;
const unsigned long HALF_PERIOD_MS = 250;
char buffer[3];
byte used = 0;
bool overflowed = false;
int selected = -1;
bool blinkMode = false;
unsigned long receivedAt = 0;
unsigned long changedAt = 0;

void setSignal(int index, bool blink, unsigned long now) {
  if (index != selected || blink != blinkMode) changedAt = now;
  selected = index;
  blinkMode = blink;
  receivedAt = now;
}

void acceptByte(char c, unsigned long now) {
  if (c == '\r') return;
  if (c != '\n') {
    if (used < sizeof(buffer)) buffer[used++] = c;
    else overflowed = true;
    return;
  }
  int index = -1;
  if (!overflowed && used == 3 && buffer[1] == ',' &&
      (buffer[2] == 'g' || buffer[2] == 'r')) {
    if (buffer[0] == 'a') index = 0;
    if (buffer[0] == 'b') index = 1;
    if (buffer[0] == 'o') index = 2;
  }
  // "x", malformed lines and unknown labels all clear the indicator.
  setSignal(index, index >= 0 && buffer[2] == 'r', now);
  used = 0;
  overflowed = false;
}

void setup() {
  Serial.begin(9600);
  for (byte i = 0; i < 3; ++i) {
    pinMode(LEDS[i], OUTPUT);
    digitalWrite(LEDS[i], LOW);
  }
}

void loop() {
  unsigned long now = millis();
  while (Serial.available() > 0) acceptByte(Serial.read(), now);
  if (selected >= 0 && now - receivedAt >= WATCHDOG_MS) {
    selected = -1;
    used = 0;
    overflowed = false;
    receivedAt = now;
  }
  bool lit = !blinkMode || ((now - changedAt) / HALF_PERIOD_MS) % 2 == 0;
  for (byte i = 0; i < 3; ++i)
    digitalWrite(LEDS[i], (selected == i && lit) ? HIGH : LOW);
}
