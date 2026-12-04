# esp32_motors: BladeVision 2.0 motion firmware

ESP-IDF 6.0 firmware for the ESP32 DevKit V1 that drives the X, Y, Z and R
stepper drivers. It is what `main_code/main3.py` talks to.

> **Status:** rewritten in December 2026 to the same HTTP interface as the
> original `esp32_motors` firmware, whose source was not kept. It has been
> syntax-checked and its step logic tested on a PC, but it has **not yet been
> built with ESP-IDF or run on the rig**. Check the pins below first.

## Wi-Fi and commands

On power-up the ESP32 starts a Wi-Fi network **`BladeVision`** (password
`bladevision2`) and serves HTTP on **192.168.4.1:80**. Connect the PC to that
network and start `python main3.py`.

| Request | Effect | Reply |
|---|---|---|
| `/x?steps=N&dir=D` (also `/y`, `/z`, `/r`) | Queue N step pulses with DIR = D (0 or 1) | `OK X steps=N dir=D pending=P` |
| `/speed?us=N` | Step half-period, 50 to 100,000 µs (one pulse = 2N µs) | `OK speed us=N` |
| `/stop` | Stop every axis and clear all queues | `OK stopped` |
| `/ping` | Connection check | `PONG bladevision-motors 1.0` |
| `/status` | Pulses still to go per axis | `X=0 Y=120 Z=0 R=0 us=1000` |

- The reply comes back as soon as the move is queued, not when it ends;
  `main3.py` waits for the camera to see the stage stop.
- Moves on one axis run in order (up to 16 queued); different axes run at
  the same time, all at the `/speed` rate. Default: 1,000 µs (500 pulses/s).
- `dir` is written to the DIR pin as is. `main3.py` handles direction
  inversion (`X_DIR_INVERT`, `Y_DIR`).
- The onboard LED is on while any axis is moving.

## Pins (check against the wiring)

| Axis | Driver | STEP | DIR |
|---|---|---|---|
| X | MKS SERVO42D | GPIO 25 | GPIO 26 |
| Y | MKS SERVO42D | GPIO 32 | GPIO 33 |
| Z | MKS SERVO42D | GPIO 18 | GPIO 19 |
| R | TB6600 | GPIO 22 | GPIO 23 |

EN is GPIO 27 for all drivers, held low (motors on). X matches the
`esp32_stepper` test program; the others are placeholders. Edit the `PINS`
table and `EN_PIN` at the top of `main/main.c` to match the rig. The Wi-Fi
name and password are set there too.

## Build and flash

```
idf.py set-target esp32
idf.py build flash monitor
```

Then test from a browser on the BladeVision network:
`http://192.168.4.1/ping`, then `http://192.168.4.1/x?steps=800&dir=1`
(800 pulses = 1 mm on X, Y and Z).
