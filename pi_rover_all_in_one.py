#!/usr/bin/env python3
"""
All-in-One Raspberry Pi Controller: Camera + TF-Luna LiDAR + Dual L298N (4 Motors)
==================================================================================
Runs a camera (Pi Camera via Picamera2 or USB webcam via OpenCV), a forward-facing
TF-Luna 1D LiDAR (UART or I2C), and two L298N motor drivers (4 DC motors)
simultaneously using dedicated worker threads and a 20 Hz control loop.

Install dependencies on Raspberry Pi OS (Bookworm / Pi 3, 4, or 5):
    sudo apt update && sudo apt install -y python3-gpiozero python3-lgpio python3-opencv python3-serial
    # Optional for CSI Pi Camera:
    sudo apt install -y python3-picamera2
    # Optional if using TF-Luna over I2C instead of UART:
    pip install smbus2

Wiring (BCM GPIO numbering — avoids I2C, SPI, and UART pins):
    L298N #1 (Front 2 Motors — ENA/ENB jumpers stay ON):
        Front-Left  -> IN1: GPIO 5,  IN2: GPIO 6
        Front-Right -> IN3: GPIO 16, IN4: GPIO 19
    L298N #2 (Back 2 Motors — ENA/ENB jumpers stay ON):
        Rear-Left   -> IN1: GPIO 20, IN2: GPIO 21
        Rear-Right  -> IN3: GPIO 23, IN4: GPIO 24
    (Optional: remove ENA/ENB jumpers and set ena_pwm=12/13/18/26 in RoverConfig.)

    TF-Luna LiDAR (UART — default, leave Pin 5 floating):
        TF-Luna 5V  -> Pi 5V
        TF-Luna GND -> Pi GND
        TF-Luna TXD -> Pi GPIO 15 (RXD, physical pin 10)
        TF-Luna RXD -> Pi GPIO 14 (TXD, physical pin 8)
        (Enable Serial hardware & disable login shell in `sudo raspi-config`,
         or plug into USB via a USB-TTL adapter and use `--lidar-port /dev/ttyUSB0`.)

    TF-Luna LiDAR (I2C — optional, tie TF-Luna Pin 5 to GND):
        TF-Luna SDA -> Pi GPIO 2 (physical pin 3)
        TF-Luna SCL -> Pi GPIO 3 (physical pin 5)
        Run with: `--lidar-interface i2c`

    Important:
      - Keep ENA/ENB jumpers ON if ena_pwm=None (PWM is applied on IN1–IN4),
        or remove them if wiring ENA/ENB to GPIO PWM pins.
      - Tie GND of both L298N boards, TF-Luna, and the battery pack to Pi GND.
      - Power the L298N +12V/VCC rails from an external battery, not the Pi 5V pin.

Usage:
    python3 pi_rover_all_in_one.py                     # Run on real hardware (UART)
    python3 pi_rover_all_in_one.py --lidar-interface i2c
    python3 pi_rover_all_in_one.py --preview           # Show live camera HUD
    python3 pi_rover_all_in_one.py --sim --duration 5  # Dry-run without hardware
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import signal
import sys
import threading
import time
from typing import Any, Optional, Tuple


# =============================================================================
# 1. CONFIGURATION — Edit pins, ports, and thresholds here
# =============================================================================

@dataclasses.dataclass(frozen=True)
class MotorPinConfig:
    """BCM GPIO pins for a single DC motor channel on an L298N."""
    name: str
    in1: int
    in2: int
    ena_pwm: Optional[int] = None  # None when ENA/ENB jumper stays ON
    invert: bool = False  # Set True if the wheel spins backward for +speed


@dataclasses.dataclass
class RoverConfig:
    # --- Dual L298N Pin Mapping (4 independent DC motors, ENA/ENB jumpers ON) ---
    # L298N #1: Front 2 motors (Front-Left = Channel A, Front-Right = Channel B)
    front_left: MotorPinConfig = MotorPinConfig("FL", in1=5, in2=6, ena_pwm=None)
    front_right: MotorPinConfig = MotorPinConfig("FR", in1=16, in2=19, ena_pwm=None)
    # L298N #2: Back 2 motors (Rear-Left = Channel A, Rear-Right = Channel B)
    rear_left: MotorPinConfig = MotorPinConfig("RL", in1=20, in2=21, ena_pwm=None)
    rear_right: MotorPinConfig = MotorPinConfig("RR", in1=23, in2=24, ena_pwm=None)

    # --- Drive & Avoidance Tuning (tuned for ~10" wide rover + dual 9V batteries) ---
    rover_width_mm: float = 254.0    # ~10 in total clearance width (8 in + 1 in each side)
    cruise_speed: float = 0.70       # Normal forward speed (0.0 to 1.0)
    min_speed: float = 0.45          # Minimum speed while slowing down
    backup_speed: float = 0.85       # Reverse speed when backing away from obstacle
    turn_speed: float = 1.0          # Full 4WD tank-turn speed (+1.0 / -1.0)
    backup_time_s: float = 0.70      # Back up before turning so rover has room to pivot
    turn_pause_s: float = 0.25       # Brief settle pause before and after turning
    turn_time_s: float = 2.50        # Minimum tank-turn duration before checking exit
    post_clear_turn_s: float = 0.60  # Extra sweep after beam clears edge so 10" body clears
    max_turn_time_s: float = 7.0     # Failsafe limit per turn attempt
    blocked_hold_s: float = 1.0      # Pause before auto-retrying in opposite direction
    max_escape_attempts: int = 4     # Failed escapes before latching STUCK
    escape_reset_s: float = 2.0      # Continuous CRUISE seconds that reset escape count
    stuck_resume_clear_s: float = 2.0  # Clear seconds needed to leave STUCK

    # --- Forward TF-Luna LiDAR ---
    lidar_interface: str = "uart"    # "uart" (default) or "i2c"
    lidar_port: str = "/dev/serial0" # Pi UART (/dev/serial0) or USB-TTL (/dev/ttyUSB0)
    lidar_baudrate: int = 115200     # TF-Luna factory default baudrate
    lidar_i2c_bus: int = 1           # /dev/i2c-1 on Raspberry Pi
    lidar_i2c_addr: int = 0x10       # TF-Luna default I2C address
    stop_distance_mm: float = 450.0  # Trigger back-up + turn below 45 cm
    clear_distance_mm: float = 750.0 # Hysteresis: must be >= 75 cm to exit turn
    slow_distance_mm: float = 850.0  # Begin slowing down below 85 cm
    min_valid_mm: float = 200.0      # TF-Luna minimum reliable range (20 cm)
    max_valid_mm: float = 8000.0     # TF-Luna maximum range (8 m)
    min_strength: int = 100          # Reject weak/noisy reflections
    lidar_timeout_s: float = 1.5     # Safety stop if TF-Luna stops reporting

    # --- Camera ---
    camera_backend: str = "auto"     # "auto", "picamera2", or "opencv"
    camera_index: int = 0            # OpenCV /dev/videoN index
    frame_width: int = 640
    frame_height: int = 480
    camera_fps: int = 30
    camera_wait_s: float = 8.0       # Hold motors until camera initializes (max seconds)
    show_preview: bool = False       # Show OpenCV HUD window (requires display)

    # --- Control Loop ---
    control_hz: float = 20.0         # Main decision loop frequency
    log_interval_s: float = 0.5      # Console telemetry print interval
    simulate: bool = False           # Dry-run mode without physical hardware
    duration_s: Optional[float] = None  # Optional auto-stop timer in seconds


# =============================================================================
# 2. THREAD-SAFE SHARED STATE
# =============================================================================

@dataclasses.dataclass
class LidarTelemetry:
    front_mm: float = float("inf")
    strength: int = 0
    temp_c: float = 0.0
    reading_count: int = 0
    last_update: float = 0.0


@dataclasses.dataclass
class CameraTelemetry:
    fps: float = 0.0
    motion_score: float = 0.0
    frame_count: int = 0
    backend: str = "none"
    last_update: float = 0.0
    latest_frame: Any = None  # numpy.ndarray when OpenCV/Picamera2 is active


@dataclasses.dataclass
class DriveTelemetry:
    left_speed: float = 0.0
    right_speed: float = 0.0
    mode: str = "INIT"


class SharedState:
    """Thread-safe container shared by Camera, TF-Luna LiDAR, and Motor Control."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lidar = LidarTelemetry()
        self._camera = CameraTelemetry()
        self._drive = DriveTelemetry()

    def update_lidar(self, front_mm: float, strength: int, temp_c: float) -> None:
        with self._lock:
            self._lidar.front_mm = front_mm
            self._lidar.strength = strength
            self._lidar.temp_c = temp_c
            self._lidar.reading_count += 1
            self._lidar.last_update = time.monotonic()

    def update_camera(
        self,
        fps: float,
        motion_score: float,
        backend: str,
        frame: Any = None,
    ) -> None:
        with self._lock:
            self._camera.fps = fps
            self._camera.motion_score = motion_score
            self._camera.backend = backend
            self._camera.frame_count += 1
            self._camera.last_update = time.monotonic()
            if frame is not None:
                self._camera.latest_frame = frame

    def update_drive(self, left_speed: float, right_speed: float, mode: str) -> None:
        with self._lock:
            self._drive.left_speed = left_speed
            self._drive.right_speed = right_speed
            self._drive.mode = mode

    def snapshot(self) -> Tuple[LidarTelemetry, CameraTelemetry, DriveTelemetry]:
        with self._lock:
            return (
                dataclasses.replace(self._lidar),
                dataclasses.replace(self._camera),
                dataclasses.replace(self._drive),
            )


# =============================================================================
# 3. DUAL L298N MOTOR CONTROLLER (FRONT BOARD + BACK BOARD)
# =============================================================================

class _SimulatedMotor:
    """Lightweight stand-in for _L298NChannel during --sim dry runs."""

    def __init__(self, pin_cfg: MotorPinConfig) -> None:
        self.pin_cfg = pin_cfg
        self.value: float = 0.0

    def forward(self, speed: float = 1.0) -> None:
        self.value = abs(speed)

    def backward(self, speed: float = 1.0) -> None:
        self.value = -abs(speed)

    def stop(self) -> None:
        self.value = 0.0

    def close(self) -> None:
        self.value = 0.0


class _L298NChannel:
    """Drives one L298N channel: PWM on ENA/ENB if wired, or PWM on IN1/IN2 if ENA/ENB jumpers stay ON."""

    def __init__(self, pin_cfg: MotorPinConfig) -> None:
        if pin_cfg.ena_pwm is None:
            from gpiozero import Motor  # type: ignore

            self._motor: Optional[Any] = Motor(
                forward=pin_cfg.in1, backward=pin_cfg.in2, pwm=True
            )
            self._in1 = None
            self._in2 = None
            self._ena = None
        else:
            from gpiozero import DigitalOutputDevice, PWMOutputDevice  # type: ignore

            self._motor = None
            self._in1 = DigitalOutputDevice(pin_cfg.in1, initial_value=False)
            self._in2 = DigitalOutputDevice(pin_cfg.in2, initial_value=False)
            self._ena = PWMOutputDevice(pin_cfg.ena_pwm, initial_value=0.0)

    def forward(self, speed: float = 1.0) -> None:
        spd = max(0.0, min(1.0, speed))
        if self._motor is not None:
            self._motor.forward(spd)
            return
        self._in2.off()
        self._in1.on()
        self._ena.value = spd

    def backward(self, speed: float = 1.0) -> None:
        spd = max(0.0, min(1.0, speed))
        if self._motor is not None:
            self._motor.backward(spd)
            return
        self._in1.off()
        self._in2.on()
        self._ena.value = spd

    def stop(self) -> None:
        if self._motor is not None:
            self._motor.stop()
            return
        self._ena.value = 0.0
        self._in1.off()
        self._in2.off()

    def close(self) -> None:
        try:
            self.stop()
        finally:
            if self._motor is not None:
                self._motor.close()
            else:
                self._ena.close()
                self._in1.close()
                self._in2.close()


class DualL298NController:
    """Controls L298N #1 (front 2 motors) and L298N #2 (back 2 motors)."""

    def __init__(self, config: RoverConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._motors: dict[str, Any] = {}
        self._pin_configs = [
            # L298N #1 (Front)
            config.front_left,
            config.front_right,
            # L298N #2 (Back)
            config.rear_left,
            config.rear_right,
        ]
        self._init_hardware()

    def _init_hardware(self) -> None:
        if self._config.simulate:
            for cfg in self._pin_configs:
                self._motors[cfg.name] = _SimulatedMotor(cfg)
            logging.info("Dual L298N initialized in SIMULATION mode (front + back boards).")
            return

        try:
            import gpiozero  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "gpiozero is required for L298N motor control. "
                "Install with: sudo apt install python3-gpiozero python3-lgpio"
            ) from exc

        for cfg in self._pin_configs:
            self._motors[cfg.name] = _L298NChannel(cfg)
        logging.info("Dual L298N initialized on GPIO (L298N #1 front, L298N #2 back).")

    @staticmethod
    def _clamp(value: float) -> float:
        return max(-1.0, min(1.0, float(value)))

    def _apply_motor(self, cfg: MotorPinConfig, speed: float) -> None:
        speed = self._clamp(speed)
        if cfg.invert:
            speed = -speed
        motor = self._motors[cfg.name]
        if abs(speed) < 0.01:
            motor.stop()
        elif speed > 0:
            motor.forward(speed)
        else:
            motor.backward(abs(speed))

    def set_motors(self, fl: float, fr: float, rl: float, rr: float) -> None:
        """Set all four motors independently in range [-1.0, 1.0]."""
        with self._lock:
            # L298N #1 (Front 2 motors)
            self._apply_motor(self._config.front_left, fl)
            self._apply_motor(self._config.front_right, fr)
            # L298N #2 (Back 2 motors)
            self._apply_motor(self._config.rear_left, rl)
            self._apply_motor(self._config.rear_right, rr)

    def drive(self, left_speed: float, right_speed: float) -> None:
        """Tank / differential drive across both front and back L298N boards."""
        left = self._clamp(left_speed)
        right = self._clamp(right_speed)
        self.set_motors(fl=left, fr=right, rl=left, rr=right)

    def stop(self) -> None:
        """Immediately halt all four motors."""
        with self._lock:
            for motor in self._motors.values():
                motor.stop()

    def close(self) -> None:
        """Stop all motors and release GPIO resources."""
        with self._lock:
            for motor in self._motors.values():
                try:
                    motor.stop()
                    motor.close()
                except Exception as exc:
                    logging.warning("Error closing motor: %s", exc)
        logging.info("Dual L298N motors stopped and GPIO released.")


# =============================================================================
# 4. FORWARD TF-LUNA LIDAR WORKER THREAD (UART OR I2C)
# =============================================================================

class TFLunaWorker(threading.Thread):
    """Continuously reads forward distance frames from a Benewake TF-Luna LiDAR."""

    def __init__(
        self,
        config: RoverConfig,
        state: SharedState,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="TFLunaWorker", daemon=True)
        self._config = config
        self._state = state
        self._stop_event = stop_event

    def run(self) -> None:
        if self._config.simulate:
            self._run_simulated()
        elif self._config.lidar_interface.lower() == "i2c":
            self._run_i2c()
        else:
            self._run_uart()

    def _run_simulated(self) -> None:
        logging.info("TF-Luna worker started in SIMULATION mode.")
        start = time.monotonic()
        while not self._stop_event.is_set():
            elapsed = time.monotonic() - start
            # Synthetic wave that periodically brings a simulated obstacle close
            front_mm = 700.0 + 450.0 * math.cos(elapsed * 1.6)
            self._state.update_lidar(
                front_mm=max(200.0, front_mm),
                strength=1200,
                temp_c=31.5,
            )
            self._stop_event.wait(0.02)  # 50 Hz simulated TF-Luna rate

    @staticmethod
    def _to_int16(raw: int) -> int:
        return raw - 0x10000 if raw >= 0x8000 else raw

    def _publish_if_valid(self, dist_cm: int, strength: int, temp_c: float) -> None:
        # TF-Luna reports strength == 65535 when overexposed/saturated (e.g. < 20 cm
        # or highly reflective surface) — treat as an immediate obstacle for safety.
        if strength == 65535:
            self._state.update_lidar(self._config.min_valid_mm, strength, temp_c)
            return

        # Weak return (< min_strength) indicates out-of-range / no reflection
        if strength < self._config.min_strength:
            self._state.update_lidar(float("inf"), strength, temp_c)
            return

        # Valid strength with non-positive distance indicates target inside blind zone
        if dist_cm <= 0:
            self._state.update_lidar(self._config.min_valid_mm, strength, temp_c)
            return

        dist_mm = dist_cm * 10.0
        if dist_mm > self._config.max_valid_mm:
            dist_mm = float("inf")
        elif dist_mm < self._config.min_valid_mm:
            dist_mm = self._config.min_valid_mm

        self._state.update_lidar(dist_mm, strength, temp_c)

    def _run_uart(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError:
            logging.error(
                "pyserial not installed. Install with: sudo apt install python3-serial"
            )
            return

        ser = None
        while not self._stop_event.is_set():
            try:
                logging.info(
                    "Opening TF-Luna UART on %s @ %d baud...",
                    self._config.lidar_port,
                    self._config.lidar_baudrate,
                )
                ser = serial.Serial(
                    self._config.lidar_port,
                    baudrate=self._config.lidar_baudrate,
                    timeout=0.5,
                )
                ser.reset_input_buffer()
                logging.info("TF-Luna UART connected.")

                # TF-Luna 9-byte packet: [0x59, 0x59, Dist_L, Dist_H, Amp_L, Amp_H, Temp_L, Temp_H, Checksum]
                buf = bytearray()
                while not self._stop_event.is_set():
                    chunk = ser.read(ser.in_waiting or 1)
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > 4096:
                        del buf[:-512]

                    latest = None
                    while len(buf) >= 9:
                        idx = buf.find(b"\x59\x59")
                        if idx == -1:
                            # Keep last byte in case it is the first 0x59 of a split header
                            del buf[: max(0, len(buf) - 1)]
                            break
                        if idx > 0:
                            del buf[:idx]
                        if len(buf) < 9:
                            break

                        frame = buf[:9]
                        if (sum(frame[:8]) & 0xFF) == frame[8]:
                            latest = bytes(frame)
                            del buf[:9]
                        else:
                            # Checksum failed — slide by 1 byte to resync
                            del buf[:1]

                    if latest is not None:
                        dist_cm = self._to_int16(latest[2] | (latest[3] << 8))
                        strength = latest[4] | (latest[5] << 8)
                        temp_raw = latest[6] | (latest[7] << 8)
                        temp_c = (temp_raw / 8.0) - 256.0
                        self._publish_if_valid(dist_cm, strength, temp_c)

            except Exception as exc:
                logging.warning("TF-Luna UART error (%s); retrying in 1s...", exc)
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass
                    ser = None
                self._stop_event.wait(1.0)

        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        logging.info("TF-Luna UART worker stopped.")

    def _run_i2c(self) -> None:
        try:
            from smbus2 import SMBus  # type: ignore
        except ImportError:
            logging.error(
                "smbus2 not installed. Install with: pip install smbus2"
            )
            return

        bus = None
        while not self._stop_event.is_set():
            try:
                logging.info(
                    "Opening TF-Luna I2C on bus %d, address 0x%02X...",
                    self._config.lidar_i2c_bus,
                    self._config.lidar_i2c_addr,
                )
                bus = SMBus(self._config.lidar_i2c_bus)
                logging.info("TF-Luna I2C connected.")

                while not self._stop_event.is_set():
                    data = bus.read_i2c_block_data(self._config.lidar_i2c_addr, 0x00, 6)
                    dist_cm = self._to_int16(data[0] | (data[1] << 8))
                    strength = data[2] | (data[3] << 8)
                    # TF-Luna I2C registers 0x04..0x05 report temperature in 0.01 deg C
                    temp_raw = self._to_int16(data[4] | (data[5] << 8))
                    temp_c = temp_raw / 100.0
                    self._publish_if_valid(dist_cm, strength, temp_c)
                    self._stop_event.wait(0.02)  # ~50 Hz polling

            except Exception as exc:
                logging.warning("TF-Luna I2C error (%s); retrying in 1s...", exc)
                if bus is not None:
                    try:
                        bus.close()
                    except Exception:
                        pass
                    bus = None
                self._stop_event.wait(1.0)

        if bus is not None:
            try:
                bus.close()
            except Exception:
                pass
        logging.info("TF-Luna I2C worker stopped.")


# =============================================================================
# 5. CAMERA WORKER THREAD (PICAMERA2 OR OPENCV)
# =============================================================================

class CameraWorker(threading.Thread):
    """Continuously captures frames and computes lightweight vision telemetry."""

    def __init__(
        self,
        config: RoverConfig,
        state: SharedState,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="CameraWorker", daemon=True)
        self._config = config
        self._state = state
        self._stop_event = stop_event

    def run(self) -> None:
        if self._config.simulate:
            self._run_simulated()
            return

        backend = self._config.camera_backend.lower()
        if backend in ("auto", "picamera2") and self._try_picamera2():
            return
        if backend in ("auto", "opencv"):
            self._run_opencv()
        elif backend != "picamera2":
            logging.error("Unknown camera_backend: %s", self._config.camera_backend)

    def _run_simulated(self) -> None:
        logging.info("Camera worker started in SIMULATION mode.")
        prev_time = time.monotonic()
        frame_idx = 0
        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            frame_idx += 1
            motion = 5.0 + 3.0 * abs(math.sin(frame_idx * 0.2))
            self._state.update_camera(
                fps=1.0 / dt,
                motion_score=motion,
                backend="simulated",
            )
            self._stop_event.wait(1.0 / self._config.camera_fps)

    def _try_picamera2(self) -> bool:
        try:
            from picamera2 import Picamera2  # type: ignore
            import cv2  # type: ignore
        except ImportError:
            if self._config.camera_backend.lower() == "picamera2":
                logging.error(
                    "Picamera2 or OpenCV not installed. "
                    "Install with: sudo apt install python3-picamera2 python3-opencv"
                )
            return False

        picam2 = None
        try:
            picam2 = Picamera2()
            # In Picamera2, "RGB888" yields BGR byte order for OpenCV.
            cam_cfg = picam2.create_preview_configuration(
                main={
                    "size": (self._config.frame_width, self._config.frame_height),
                    "format": "RGB888",
                }
            )
            picam2.configure(cam_cfg)
            picam2.start()
            logging.info("Camera started via Picamera2.")
        except Exception as exc:
            if self._config.camera_backend.lower() == "auto":
                logging.warning("Picamera2 unavailable (%s); falling back to OpenCV.", exc)
            else:
                logging.error("Picamera2 failed to start (%s).", exc)
            if picam2 is not None:
                try:
                    picam2.close()
                except Exception:
                    pass
            return False

        prev_gray = None
        prev_time = time.monotonic()
        try:
            while not self._stop_event.is_set():
                try:
                    frame = picam2.capture_array()
                except Exception as exc:
                    logging.warning("Picamera2 capture error (%s); retrying...", exc)
                    self._stop_event.wait(0.1)
                    continue
                prev_gray, prev_time = self._process_frame(
                    frame, prev_gray, prev_time, "picamera2", cv2
                )
        finally:
            try:
                picam2.stop()
                picam2.close()
            except Exception:
                pass
            logging.info("Picamera2 released.")
        return True

    def _run_opencv(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            logging.error(
                "OpenCV not installed. Install with: sudo apt install python3-opencv"
            )
            return

        cap = cv2.VideoCapture(self._config.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self._config.camera_fps)

        if not cap.isOpened():
            logging.error(
                "Could not open camera index %d via OpenCV.",
                self._config.camera_index,
            )
            return

        logging.info("Camera started via OpenCV (index %d).", self._config.camera_index)
        prev_gray = None
        prev_time = time.monotonic()
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    logging.warning("Camera frame read failed; retrying...")
                    self._stop_event.wait(0.1)
                    continue
                prev_gray, prev_time = self._process_frame(
                    frame, prev_gray, prev_time, "opencv", cv2
                )
        finally:
            cap.release()
            logging.info("OpenCV camera released.")

    def _process_frame(
        self,
        frame: Any,
        prev_gray: Any,
        prev_time: float,
        backend: str,
        cv2: Any,
    ) -> Tuple[Any, float]:
        now = time.monotonic()
        dt = max(now - prev_time, 1e-6)
        fps = 1.0 / dt

        # Downscale grayscale frame for fast motion detection on Pi CPU
        small = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            motion_score = float(diff.mean())
        else:
            motion_score = 0.0

        self._state.update_camera(
            fps=fps,
            motion_score=motion_score,
            backend=backend,
            frame=frame if self._config.show_preview else None,
        )
        return gray, now


# =============================================================================
# 6. MAIN ROVER APPLICATION (1D TF-LUNA OBSTACLE-AVOIDANCE STATE MACHINE)
# =============================================================================

class RoverApp:
    """Runs Camera, forward TF-Luna LiDAR, and Dual L298N motors simultaneously."""

    def __init__(self, config: RoverConfig) -> None:
        self._config = config
        self._stop_event = threading.Event()
        self._state = SharedState()
        self._motors = DualL298NController(config)
        self._lidar_worker = TFLunaWorker(config, self._state, self._stop_event)
        self._camera_worker = CameraWorker(config, self._state, self._stop_event)
        self._preview_disabled = not config.show_preview
        self._camera_ready = False

        # Avoidance maneuver state for a forward-only 1D LiDAR
        self._maneuver: str = "NONE"       # "NONE", "BACK_UP", "TURN_WAIT", "TURN", "CLEAR_WAIT", "BLOCKED", "STUCK"
        self._maneuver_until: float = 0.0
        self._turn_start: float = 0.0
        self._turn_deadline: float = 0.0
        self._clear_since: Optional[float] = None
        self._cruise_since: Optional[float] = None
        self._escape_attempts: int = 0
        self._turn_dir: int = 1            # +1 = turn right, -1 = turn left (flips on retry)

    def request_shutdown(self, *_args: Any) -> None:
        # Signal-safe: only set the event (avoid logging inside a signal handler)
        self._stop_event.set()

    def _turn_command(self) -> Tuple[float, float, str]:
        """Full 4WD tank turn (equal and opposite left/right speeds)."""
        mode = "TURN_RIGHT" if self._turn_dir > 0 else "TURN_LEFT"
        left = self._config.turn_speed * self._turn_dir
        right = -self._config.turn_speed * self._turn_dir
        return left, right, mode

    def _start_turn(self, now: float) -> Tuple[float, float, str]:
        self._maneuver = "TURN"
        self._turn_start = now
        self._clear_since = None
        self._maneuver_until = now + self._config.turn_time_s
        self._turn_deadline = now + self._config.max_turn_time_s
        return self._turn_command()

    def _register_failed_escape(self) -> bool:
        """Increment failed escape counter; latch STUCK once max_escape_attempts is reached."""
        self._escape_attempts += 1
        if self._escape_attempts >= self._config.max_escape_attempts:
            self._maneuver = "STUCK"
            self._clear_since = None
            logging.warning(
                "Escape failed %d times; entering STUCK until path clears.",
                self._escape_attempts,
            )
            return True
        return False

    def _compute_drive_command(
        self, lidar: LidarTelemetry, now: float
    ) -> Tuple[float, float, str]:
        """Autonomous avoidance state machine for a forward-only TF-Luna LiDAR."""
        cfg = self._config

        # Failsafe: stop if no fresh TF-Luna reading has arrived recently
        if lidar.last_update == 0.0 or (now - lidar.last_update) > cfg.lidar_timeout_s:
            self._maneuver = "NONE"
            self._clear_since = None
            self._cruise_since = None
            return 0.0, 0.0, "WAIT_LIDAR"

        # Latch STUCK after repeated failed escapes; resume only once path stays clear
        if self._maneuver == "STUCK":
            if lidar.front_mm >= cfg.clear_distance_mm:
                if self._clear_since is None:
                    self._clear_since = now
                elif (now - self._clear_since) >= cfg.stuck_resume_clear_s:
                    self._escape_attempts = 0
                    self._clear_since = None
                    self._maneuver = "NONE"
            else:
                self._clear_since = None
            if self._maneuver == "STUCK":
                return 0.0, 0.0, "STUCK"

        # Brief hold if a turn timed out, then auto-retry in the opposite direction
        if self._maneuver == "BLOCKED":
            if lidar.front_mm >= cfg.clear_distance_mm:
                self._maneuver = "NONE"
            elif now >= self._maneuver_until:
                self._maneuver = "BACK_UP"
                self._maneuver_until = now + cfg.backup_time_s
                return -cfg.backup_speed, -cfg.backup_speed, "BACK_UP"
            else:
                return 0.0, 0.0, "BLOCKED"

        # Step 1 of avoidance: reverse away from the obstacle
        if self._maneuver == "BACK_UP":
            if now < self._maneuver_until:
                return -cfg.backup_speed, -cfg.backup_speed, "BACK_UP"
            if cfg.turn_pause_s > 0.0:
                self._maneuver = "TURN_WAIT"
                self._maneuver_until = now + cfg.turn_pause_s
                return 0.0, 0.0, "TURN_WAIT"
            return self._start_turn(now)

        # Step 1.5: let reverse momentum settle and 9V batteries recover before turning
        if self._maneuver == "TURN_WAIT":
            if now < self._maneuver_until:
                return 0.0, 0.0, "TURN_WAIT"
            return self._start_turn(now)

        # Step 2 of avoidance: pivot until minimum turn time elapses AND path ahead is clear
        if self._maneuver == "TURN":
            # If the rover got wedged right up against an obstacle while turning, back out & flip
            if lidar.front_mm <= 260.0 and (now - self._turn_start) >= 0.4:
                if self._register_failed_escape():
                    return 0.0, 0.0, "STUCK"
                self._turn_dir *= -1
                self._maneuver = "BACK_UP"
                self._maneuver_until = now + cfg.backup_time_s
                return -cfg.backup_speed, -cfg.backup_speed, "BACK_UP"
            if lidar.front_mm < cfg.clear_distance_mm and now >= self._turn_deadline:
                if self._register_failed_escape():
                    return 0.0, 0.0, "STUCK"
                # Pause briefly then retry in the opposite direction
                self._maneuver = "BLOCKED"
                self._maneuver_until = now + cfg.blocked_hold_s
                self._turn_dir *= -1
                return 0.0, 0.0, "BLOCKED"
            if lidar.front_mm >= cfg.clear_distance_mm:
                if self._clear_since is None:
                    self._clear_since = now
            else:
                self._clear_since = None
            clear_held = (
                self._clear_since is not None
                and (now - self._clear_since) >= cfg.post_clear_turn_s
            )
            if now < self._maneuver_until or (not clear_held and now < self._turn_deadline):
                return self._turn_command()
            if cfg.turn_pause_s > 0.0:
                self._maneuver = "CLEAR_WAIT"
                self._maneuver_until = now + cfg.turn_pause_s
                return 0.0, 0.0, "CLEAR_WAIT"
            # Path is clear — keep this working direction and resume driving
            self._maneuver = "NONE"

        # Step 3: brief pause after turning to confirm the path ahead stays clear
        if self._maneuver == "CLEAR_WAIT":
            if now < self._maneuver_until:
                return 0.0, 0.0, "CLEAR_WAIT"
            if lidar.front_mm < cfg.clear_distance_mm:
                return self._start_turn(now)
            self._maneuver = "NONE"

        # Trigger avoidance if something is closer than stop_distance_mm
        if lidar.front_mm < cfg.stop_distance_mm:
            self._cruise_since = None
            self._maneuver = "BACK_UP"
            self._maneuver_until = now + cfg.backup_time_s
            return -cfg.backup_speed, -cfg.backup_speed, "BACK_UP"

        # Caution zone: smoothly slow down as an obstacle approaches
        if lidar.front_mm < cfg.slow_distance_mm:
            self._cruise_since = None
            span = max(cfg.slow_distance_mm - cfg.stop_distance_mm, 1.0)
            ratio = (lidar.front_mm - cfg.stop_distance_mm) / span
            speed = cfg.min_speed + ratio * (cfg.cruise_speed - cfg.min_speed)
            return speed, speed, "CAUTION"

        # Reset escape counter only after sustained clear cruising
        if self._cruise_since is None:
            self._cruise_since = now
        elif (now - self._cruise_since) >= cfg.escape_reset_s:
            self._escape_attempts = 0

        return cfg.cruise_speed, cfg.cruise_speed, "CRUISE"

    def _render_preview_if_enabled(
        self,
        lidar: LidarTelemetry,
        cam: CameraTelemetry,
        drive: DriveTelemetry,
    ) -> None:
        if self._preview_disabled or cam.latest_frame is None:
            return
        try:
            import cv2  # type: ignore

            hud = cam.latest_frame.copy()
            dist_txt = f"{lidar.front_mm:.0f} mm" if math.isfinite(lidar.front_mm) else "CLEAR"
            lines = [
                f"MODE: {drive.mode} | L:{drive.left_speed:+.2f} R:{drive.right_speed:+.2f}",
                f"TF-LUNA: {dist_txt} | Strength:{lidar.strength}",
                f"CAM ({cam.backend}): {cam.fps:.1f} FPS | Motion: {cam.motion_score:.1f}",
            ]
            for idx, text in enumerate(lines):
                cv2.putText(
                    hud,
                    text,
                    (10, 26 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow("Pi Rover HUD (press q to quit)", hud)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.request_shutdown()
        except Exception as exc:
            logging.warning("Preview unavailable (%s); disabling HUD.", exc)
            self._preview_disabled = True

    def run(self) -> None:
        try:
            signal.signal(signal.SIGINT, self.request_shutdown)
            signal.signal(signal.SIGTERM, self.request_shutdown)
            if hasattr(signal, "SIGTSTP"):
                # Treat Ctrl+Z as a clean shutdown so motors never stay stuck spinning
                signal.signal(signal.SIGTSTP, self.request_shutdown)

            logging.info("Starting Camera and TF-Luna worker threads...")
            self._lidar_worker.start()
            self._camera_worker.start()

            loop_period = 1.0 / self._config.control_hz
            start_time = time.monotonic()
            last_log = 0.0

            while not self._stop_event.is_set():
                tick_start = time.monotonic()

                if (
                    self._config.duration_s is not None
                    and (tick_start - start_time) >= self._config.duration_s
                ):
                    logging.info("Reached configured duration (%.1fs).", self._config.duration_s)
                    self.request_shutdown()
                    break

                lidar, cam, _ = self._state.snapshot()
                if not self._camera_ready:
                    if (
                        cam.frame_count > 0
                        or not self._camera_worker.is_alive()
                        or (tick_start - start_time) >= self._config.camera_wait_s
                    ):
                        self._camera_ready = True
                if not self._camera_ready:
                    left_spd, right_spd, mode = 0.0, 0.0, "WAIT_CAM"
                else:
                    left_spd, right_spd, mode = self._compute_drive_command(lidar, tick_start)
                self._motors.drive(left_spd, right_spd)
                self._state.update_drive(left_spd, right_spd, mode)

                drive = DriveTelemetry(left_speed=left_spd, right_speed=right_spd, mode=mode)
                self._render_preview_if_enabled(lidar, cam, drive)

                if (tick_start - last_log) >= self._config.log_interval_s:
                    dist_str = (
                        f"{lidar.front_mm:6.0f} mm"
                        if math.isfinite(lidar.front_mm)
                        else " CLEAR   "
                    )
                    logging.info(
                        "[%-10s] Motors(L=%+.2f R=%+.2f) | "
                        "TF-Luna(%s, str=%d, n=%d) | "
                        "Cam(%s %.1f FPS, motion=%.1f, frames=%d)",
                        drive.mode,
                        drive.left_speed,
                        drive.right_speed,
                        dist_str,
                        lidar.strength,
                        lidar.reading_count,
                        cam.backend,
                        cam.fps,
                        cam.motion_score,
                        cam.frame_count,
                    )
                    last_log = tick_start

                elapsed = time.monotonic() - tick_start
                sleep_time = max(0.0, loop_period - elapsed)
                self._stop_event.wait(sleep_time)
        finally:
            self._stop_event.set()
            logging.info("Shutting down subsystems...")
            self._motors.close()
            self._lidar_worker.join(timeout=3.0)
            self._camera_worker.join(timeout=3.0)
            if self._config.show_preview and not self._preview_disabled:
                try:
                    import cv2  # type: ignore

                    cv2.destroyAllWindows()
                except Exception:
                    pass
            logging.info("All subsystems cleanly shut down.")


# =============================================================================
# 7. CLI ENTRY POINT
# =============================================================================

def parse_args() -> RoverConfig:
    parser = argparse.ArgumentParser(
        description="All-in-one Raspberry Pi Camera + TF-Luna LiDAR + Dual L298N controller."
    )
    parser.add_argument(
        "--lidar-interface",
        choices=("uart", "i2c"),
        default="uart",
        help="TF-Luna interface: uart (default) or i2c (requires TF-Luna Pin 5 to GND)",
    )
    parser.add_argument(
        "--lidar-port",
        default="/dev/serial0",
        help="UART device for TF-Luna (default: /dev/serial0; use /dev/ttyUSB0 for USB-TTL)",
    )
    parser.add_argument(
        "--lidar-baud",
        type=int,
        default=115200,
        help="TF-Luna UART baudrate (default: 115200)",
    )
    parser.add_argument(
        "--camera-backend",
        choices=("auto", "picamera2", "opencv"),
        default="auto",
        help="Camera backend (default: auto)",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show live OpenCV HUD window (requires desktop display)",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Run in simulation mode without physical Pi hardware",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional runtime limit in seconds",
    )
    args = parser.parse_args()

    return RoverConfig(
        lidar_interface=args.lidar_interface,
        lidar_port=args.lidar_port,
        lidar_baudrate=args.lidar_baud,
        camera_backend=args.camera_backend,
        camera_index=args.camera_index,
        show_preview=args.preview,
        simulate=args.sim,
        duration_s=args.duration,
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    config = parse_args()
    app = RoverApp(config)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
