# esp32_stepper: driver bring-up test

ESP-IDF 6.0 program for an ESP32 DevKit V1 that checks one stepper axis
before the rig firmware is flashed.

- STEP on GPIO 25, DIR on GPIO 26, EN on GPIO 27 (EN low = motor on).
- STEP is an 800 Hz square wave from the LEDC peripheral. With the
  MKS SERVO42D set to 16 microsteps (3,200 pulses/rev) that is
  90° per second.
- DIR flips every second, so the motor turns 90° one way, then back.
- The onboard LED (GPIO 2) blinks at 2 Hz while it runs.

Build and flash:

    idf.py set-target esp32
    idf.py build flash monitor
