# Autonomous Navigation Rover -- Intelligent and Autonomous Systems

A LiDAR-based autonomous mobile rover capable of real-time SLAM (Simultaneous Localization and Mapping), manual teleoperation via Xbox controller or keyboard, and autonomous point-to-point navigation through click-to-navigate and frontier-based exploration. Built entirely in Python without ROS dependencies for the core navigation stack.

Phase 3 moves the whole stack **on board**: SLAM, planning, obstacle avoidance and control run on a Raspberry Pi 4B mounted on a Waveshare UGV Beast tracked chassis, and the PC is only a viewer.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Hardware](#hardware)
- [Software Architecture](#software-architecture)
  - [Phase 1 -- Manual Teleoperation and LiDAR Mapping](#phase-1----manual-teleoperation-and-lidar-mapping)
  - [Phase 2 -- Autonomous Navigation](#phase-2----autonomous-navigation)
  - [Phase 3 -- On-board Autonomy (Raspberry Pi + UGV Beast)](#phase-3----on-board-autonomy-raspberry-pi--ugv-beast)
- [Module Reference](#module-reference)
- [Prerequisites](#prerequisites)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
  - [Running Manual Teleoperation (Phase 1)](#running-manual-teleoperation-phase-1)
  - [Running Hybrid Control (Phase 2)](#running-hybrid-control-phase-2)
  - [Running Autonomous Frontier Exploration (Phase 2)](#running-autonomous-frontier-exploration-phase-2)
  - [Running the On-board Stack (Phase 3)](#running-the-on-board-stack-phase-3)
- [Controls](#controls)
- [Configuration](#configuration)
- [How It Works](#how-it-works)
  - [SLAM Pipeline](#slam-pipeline)
  - [Path Planning](#path-planning)
  - [Path Tracking](#path-tracking)
  - [Obstacle Avoidance](#obstacle-avoidance)
  - [Phase 3 Internals](#phase-3-internals)
- [Project Structure](#project-structure)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

This project was developed as part of the **Intelligent and Autonomous Systems (IAS)** course. The objective was to build a mobile rover system that can:

1. Be manually controlled via an Xbox gamepad or keyboard.
2. Build a real-time 2D occupancy grid map of its environment using LiDAR.
3. Autonomously navigate from its current position to a user-specified goal point on the map.
4. Autonomously explore unmapped areas using frontier-based exploration.

The project was executed in three phases:

- **Phase 1 (Mid-Evaluation):** Manual teleoperation of the rover using an Xbox controller, with simultaneous LiDAR-based SLAM for real-time mapping and localization.
- **Phase 2 (Final Evaluation):** Full autonomous navigation where a user clicks a destination on the live map and the rover plans and follows a collision-free path to reach it, along with a fully autonomous frontier exploration mode.
- **Phase 3 (On-board Autonomy):** The complete stack runs on a Raspberry Pi 4B on the rover itself, talking to the motor board over UART. It adds a gated scan-to-map SLAM, an always-on obstacle guard with memory of the LiDAR's blind zone, a clearance-aware planner with re-routing, a smooth path follower, a headless mode with a desktop GUI, and full run logging for offline replay. In this phase the rover was moved to a Waveshare UGV Beast tracked chassis with closed-loop motors.

---

## Hardware

| Component         | Specification                                                    |
|-------------------|------------------------------------------------------------------|
| **Rover Base**    | Waveshare 4WD Mobile Rover, differential drive                   |
| **Driver Board**  | ESP32 (Waveshare General Driver for Robots)                      |
| **Compute**       | Host PC (Windows/Linux); Raspberry Pi 5 migration in progress    |
| **LiDAR**         | 2D YDLiDAR G4 (360-degree, connected via USB)                    |
| **IMU**           | 9-axis IMU onboard the ESP32, polled over HTTP / UART            |
| **Communication** | WiFi (HTTP JSON commands) or wired UART (115200 baud, pyserial)  |
| **Wheel Base**    | 0.17 m (centre-to-centre wheel distance)                         |

**Phase 3 hardware**

| Component         | Specification                                                    |
|-------------------|------------------------------------------------------------------|
| **Rover Base**    | Waveshare UGV Beast, tracked skid-steer, 232 x 197 mm, ~2 kg     |
| **Driver Board**  | ESP32 sub-controller with encoders, closed-loop track speed (`{"T":1}` L/R in m/s, max ~0.35 m/s) |
| **Compute**       | Raspberry Pi 4B (8 GB), Debian 13, Python 3.13, numba            |
| **LiDAR**         | YDLiDAR G4 on USB (own 5 V supply), ~9.7 Hz, ~930 points/scan, minimum range 0.26 m |
| **IMU**           | ICM-20948 on the driver board; gyro rate `gz` read from the `T:1001` status stream (~32 Hz), 16.25 raw units per deg/s |
| **Communication** | Pi header UART `/dev/serial0`, 115200 baud, JSON lines           |
| **Odometry**      | Track odometry `odl`/`odr` (cm) in the status stream            |

The first Phase 3 runs used the Waveshare WAVE ROVER (4WD, open-loop PWM duty, no encoders); the stack supports both bases through `config_local.py`.

The rover accepts JSON motor commands over HTTP:
```
GET http://<ROVER_IP>/js?json={"T":1,"L":<left_speed>,"R":<right_speed>}
```
where `L` and `R` are floating-point wheel speeds (e.g., -0.45 to +0.45 m/s).

---

## Software Architecture

The entire core navigation and SLAM stack is written in **pure Python** with no ROS dependency. This was a deliberate design choice to maintain a lean, custom, low-latency control pipeline.

### Phase 1 -- Manual Teleoperation and LiDAR Mapping

Located in the **`phase1_teleop/`** directory. Provides:

- **Xbox controller teleoperation** via ROS2 `joy` node for gamepad input, translated to HTTP motor commands.
- **Real-time ICP-SLAM** using the YDLiDAR G4 sensor, with a live Matplotlib dashboard showing the occupancy map, polar scan, robot pose, ICP error, and system statistics.
- **Simulation mode** for testing the SLAM pipeline without hardware.

### Phase 2 -- Autonomous Navigation

Located in the **`phase2_autonomous/`** directory. Extends Phase 1 with:

- **Click-to-navigate:** Click any point on the live occupancy map and the rover autonomously drives there.
- **A\* path planning** on the inflated occupancy grid with 8-connected movement.
- **Pure Pursuit and Rotate-and-Drive controllers** for smooth path following.
- **IMU-ICP complementary filter fusion** for improved heading estimation.
- **Multi-sector obstacle proximity detection** with graduated alerts (clear/warning/critical).
- **Stuck detection and escape manoeuvres** (reverse, spin) when the rover is unable to make progress.
- **Frontier-based autonomous exploration** that detects boundaries between known and unknown space, plans paths to them, and systematically explores the entire reachable environment.
- **Map save/resume** via `.npz` files for persistent mapping sessions.

### Phase 3 -- On-board Autonomy (Raspberry Pi + UGV Beast)

Located in the **`phase3_onboard/`** package. Everything runs on the Pi; the PC only displays and sends commands. Main features:

- **SLAM v3:** each LiDAR revolution is de-skewed with the gyro, matched against the *map* (not the previous scan) with a correlative search plus Gauss-Newton refinement, and accepted only if it passes quality gates (inliers, RMS, agreement with the gyro, plausible speed, ambiguity, degeneracy). Rejected frames never write the map; repeated rejections set **LOST** and stop the rover until it is re-localised.
- **LiDAR in its own process:** the YDLiDAR SDK holds Python's global interpreter lock while it waits for a revolution, which froze every other thread for ~95 ms per scan. The reader now runs in a separate process (`lidar_proc.py`), so IMU samples arrive evenly.
- **Obstacle guard (`nav/guard.py`):** checks every motor command (manual, autonomous and test) before it reaches the motors. It slows and stops only for obstacles in the rover's straight-ahead lane, with a speed-dependent stopping distance, and stops while the obstacle is still outside the LiDAR's 0.26 m blind zone. Points that vanish when the rover gets close are remembered.
- **Clearance planner (`nav/planner2.py`):** A* on a clearance map that prefers to stay away from obstacles, avoids closed-in pockets, still uses narrow gaps when needed, and rounds corners into smooth curves.
- **Re-routing and dead ends:** a new obstacle on the path triggers an immediate re-plan; the rover turns in place toward the new route. It only backs up when both sides are blocked, and marks that gap so the next route goes elsewhere.
- **Smooth path follower:** pure pursuit with yaw-rate feedback, turning in place only when the path doubles back.
- **Headless mode with desktop GUI:** an SSH console plus a TCP link to a Tkinter GUI (live map, click-to-goal, WASD driving, health panel). A watchdog stops the rover if the controlling GUI disconnects or goes silent.
- **Run logging and replay:** every run writes all UART traffic, scans and SLAM results, so a run can be replayed offline with the same SLAM code.

---

## Module Reference

### `phase1_teleop/` Directory (Phase 1)

| File                    | Description                                                                                   |
|-------------------------|-----------------------------------------------------------------------------------------------|
| `joy_rover_http.py`     | ROS2 node that subscribes to Xbox controller input and sends HTTP motor commands to the rover. Uses a `PreconnectPool` for low-latency TCP communication. |
| `joy_rover_launch.py`   | ROS2 launch file that starts both the `joy` node (gamepad driver) and `joy_rover_http` node.  |
| `LiDAR.py`              | Standalone ICP-SLAM implementation with occupancy grid mapping, a simulated LiDAR for offline testing, and a real-time Matplotlib dashboard. |

### `phase2_autonomous/` Directory (Phase 2)

| File         | Description                                                                                          |
|--------------|------------------------------------------------------------------------------------------------------|
| `config.py`  | Centralised configuration for all hardware, SLAM, navigation, and control parameters. All other modules import from here. |
| `slam.py`    | Production SLAM engine with ICP scan-matching, occupancy grid mapping, IMU fusion via complementary filter, multi-sector proximity detection, and a real-time Matplotlib visualiser. No simulation fallback. |
| `nav.py`     | Navigation utilities: A\* planner with obstacle inflation, `RotateAndDriveController` for path tracking, `PreconnectPool` for motor communication, and HTTP request helpers. |
| `hybrid.py`  | **Main entry point.** Hybrid manual + autonomous control. Supports keyboard (WASD), Xbox gamepad, and click-to-navigate on the live map. Runs SLAM, IMU polling, manual control, and autonomous navigation as concurrent threads. |
| `auto.py`    | Fully autonomous frontier-based exploration. Detects frontiers (boundaries of explored/unexplored space), plans paths via A\*, follows them with Pure Pursuit, and handles obstacle stops and stuck-escape recovery through a finite-state machine. |

### `phase3_onboard/` Package (Phase 3)

| File / folder              | Description |
|----------------------------|-------------|
| `main.py`                  | **Main entry point.** Starts the runtime (LiDAR, link, SLAM, navigation, system monitor) in web mode (port 8080), `--headless` mode (SSH console + GUI server on port 8765) or `--sim`. |
| `headless.py`              | SSH console: `goal X Y`, `stop`, `status`, `save`, `snap`, `resume`, `spin DUTY SEC`, `fwd DUTY SEC`. |
| `gui.py`                   | Desktop GUI (Tkinter + numpy) for the PC or the Pi desktop; also opens saved maps offline. |
| `gui_server.py`            | TCP server inside the headless runtime: state at 10 Hz, map at 1 Hz, commands, controller watchdog, IMU health. |
| `config.py`                | All defaults. Per-rover values go in `config_local.py` (git-ignored), which overrides them. |
| `rover_link.py`            | The only code that talks to the ESP32: one writer thread streams motor commands at 25 Hz with a time-to-live watchdog; every line in and out is timestamped and logged. |
| `lidar.py`, `lidar_proc.py`| YDLiDAR reader, and the wrapper that runs it in a separate process. |
| `imu.py`                   | Gyro parsing and yaw integration with standstill bias estimation. |
| `slam/`                    | SLAM v3: `engine.py` (prior, gate, fusion, map update), `matcher.py`, `grid.py` (occupancy grid), `preprocess.py`. |
| `nav/`                     | `planner.py` (original A*), `planner2.py` (clearance planner), `control.py` (path follower, proximity, stuck monitor), `guard.py` (obstacle guard, obstacle memory, re-routing, smooth follower). |
| `tools/`                   | Offline and test tools (see below). |

Selected tools (`python -m phase3_onboard.tools.<name>`):

| Tool               | Purpose |
|--------------------|---------|
| `replay`           | Re-run SLAM offline on a logged run (`--pipeline v3`). |
| `diagnose`         | IMU gaps, rotation per scan, spikes and gyro bias of a run. |
| `gil_probe`        | Measures how long the LiDAR driver freezes other Python threads (`--proc` tests the separate-process fix). |
| `imu_timing`       | IMU arrival rate, gaps and bunching from a run log. |
| `beast_check`      | First check of the UGV Beast board: status fields, voltage, drive direction, gyro sign. |
| `beast_gyro_cal`   | Gyro scale calibration by turning the rover one full turn by hand. |
| `apply_lidar_proc`, `apply_guard` | One-time patches of `main.py` that enable the LiDAR process and the obstacle guard (`--undo` restores). |

### `docs/` Directory

| File                     | Description                                                                     |
|--------------------------|---------------------------------------------------------------------------------|
| `Commands.txt`           | Quick-reference commands for fetching IMU data and starting the controller nodes. |
| `system description.txt` | Detailed system architecture notes, known issues, and planned improvements.     |

---

## Prerequisites

- Python 3.10 or later
- A YDLiDAR G4 (or compatible) sensor connected via USB
- A Waveshare 4WD rover on the same WiFi network (or connected via UART)
- An Xbox-compatible gamepad (optional; keyboard control is always available)
- Phase 3: a Raspberry Pi 4B with the UART enabled (`enable_uart=1`, `dtoverlay=disable-bt`, serial console off), Python 3.11+ with numpy, numba, pyserial and the YDLiDAR SDK Python bindings; Tkinter and numpy on the PC for the GUI

---

## Setup and Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/IAS-Autonomous-Rover.git
   cd IAS-Autonomous-Rover
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Phase 1 only) Install ROS2 and the `joy` package if using the Xbox controller via ROS2:
   ```bash
   sudo apt install ros-<distro>-joy
   ```

4. Configure hardware parameters in `phase2_autonomous/config.py`:
   - Set `LIDAR_PORT` to match your LiDAR's serial port (e.g., `COM5` on Windows, `/dev/ttyUSB0` on Linux).
   - Set `ROVER_IP` to your rover's IP address on the network.

5. On Linux, add your user to the `dialout` group for serial port access:
   ```bash
   sudo usermod -aG dialout $USER
   ```
   Log out and back in for the change to take effect.

---

## Usage

### Running Manual Teleoperation (Phase 1)

Start the LiDAR SLAM dashboard (standalone, no rover control):
```bash
cd phase1_teleop
python LiDAR.py
```

Start the Xbox controller teleoperation (requires ROS2):
```bash
# Terminal 1
ros2 run joy joy_node --ros-args -p deadzone:=0.05

# Terminal 2
cd phase1_teleop
python3 joy_rover_http.py
```

### Running Hybrid Control (Phase 2)

This is the primary mode for operating the rover with both manual and autonomous capabilities:
```bash
cd phase2_autonomous
python hybrid.py
```

To resume from a previously saved map:
```bash
python hybrid.py --map mymap.npz
```

### Running Autonomous Frontier Exploration (Phase 2)

For fully autonomous exploration without manual intervention:
```bash
cd phase2_autonomous
python auto.py
```

### Running the On-board Stack (Phase 3)

On the Pi (over SSH), from the repository root:
```bash
source .venv/bin/activate
python -m phase3_onboard.main --headless          # SSH console + GUI link on port 8765
python -m phase3_onboard.main --headless --map maps/map_x.npz --init-pose 0 0 0   # resume a saved map
python -m phase3_onboard.main                     # browser UI on http://<pi>:8080
python -m phase3_onboard.main --sim               # whole stack against the simulator
```

On the PC:
```bash
python phase3_onboard/gui.py --host <pi-address>  # live
python phase3_onboard/gui.py --map map_x.npz      # view a saved map offline
```

Each run writes a log folder in `runs/` and maps go to `maps/`. Do not start the headless runtime under `nohup`: closing the SSH session is one of the ways it stops the rover.

First run on a new UGV Beast (runtime stopped): `tools.beast_check`, then `tools.beast_gyro_cal`, then copy the printed values into `config_local.py`.

---

## Controls

When running `hybrid.py`:

| Input                    | Action                                         |
|--------------------------|-------------------------------------------------|
| `W` / Arrow Up           | Drive forward                                  |
| `S` / Arrow Down         | Drive backward                                 |
| `A` / Arrow Left         | Turn left                                      |
| `D` / Arrow Right        | Turn right                                     |
| `Space`                  | Emergency stop / cancel autonomous navigation  |
| `M`                      | Save current map to `.npz` file                |
| `Escape`                 | Shut down and exit                             |
| Left-click on map        | Set autonomous navigation goal                 |
| Xbox LB + Triggers/Stick | Manual driving (gamepad)                       |

Manual input (keyboard or gamepad) automatically overrides and cancels any active autonomous navigation.

In the Phase 3 GUI (`gui.py`): click on the map = goal, WASD / arrows = drive, Space or Esc = stop, M = save map, drag = pan, mouse wheel = zoom, F = follow the rover. Buttons: Save, Snapshot, Resume (clear LOST), Fit, and a test panel for timed spins and straight runs. Closing the GUI, or losing its connection for more than 1 s, stops the rover.

---

## Configuration

All tunable parameters are centralised in `phase2_autonomous/config.py`:

| Parameter              | Default   | Description                                        |
|------------------------|-----------|----------------------------------------------------|
| `MAP_RES_M`            | 0.05 m    | Occupancy grid resolution (metres per cell)        |
| `MAP_SIZE_M`           | 20.0 m    | Total map side length                              |
| `ICP_MAX_ITER`         | 30        | Maximum ICP iterations per scan frame              |
| `ICP_MAX_DIST`         | 0.30 m    | Maximum correspondence distance for ICP matching   |
| `IMU_ALPHA`            | 0.7       | Complementary filter weight (0.7 = 70% ICP trust)  |
| `MAX_LINEAR_SPEED`     | 0.45 m/s  | Maximum rover forward/reverse speed                |
| `MAX_ANGULAR_SPEED`    | 1.5 rad/s | Maximum turning speed                              |
| `INFLATION_RADIUS_M`   | 0.10 m    | Obstacle inflation for A\* planning                |
| `GOAL_TOLERANCE_M`     | 0.30 m    | Distance threshold to consider a goal reached      |
| `STUCK_TIMEOUT_S`      | 6.0 s     | Time without movement before stuck-escape triggers |
| `OBSTACLE_WARN_M`      | 0.30 m    | Warning proximity threshold                        |
| `OBSTACLE_CRIT_M`      | 0.12 m    | Critical proximity threshold (emergency stop)      |

### Phase 3 configuration

Defaults live in `phase3_onboard/config.py`; put rover-specific values in `phase3_onboard/config_local.py`. On the UGV Beast every "duty" value is a track speed in m/s. Values used on our Beast:

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `INVERT_FWD` | `False` | positive command drives toward the front |
| `IMU_POLL_HZ` / `IMU_REPLY_TYPES` | `0` / `(1001,)` | gyro comes in the status stream, no polling |
| `IMU_GYRO_SCALE` | `radians(1)/16.252` | from `beast_gyro_cal` |
| `FEEDBACK_INTERVAL_MS` / `BOARD_HEARTBEAT_MS` | `30` / `1000` | status rate; board stops itself after 1 s without commands |
| `AUTO_FWD_DUTY` / `AUTO_TURN_DUTY_MAX` | `0.25` / `0.25` | autonomous speeds (m/s) |
| `MANUAL_MAX_DUTY` / `MANUAL_TURN_DUTY` | `0.30` / `0.25` | manual speeds (m/s) |
| `ROBOT_FRONT_M`, `ROBOT_BACK_M`, `ROBOT_HALF_WIDTH_M` | measured | footprint from the LiDAR centre, used by the guard and planner |
| `GUARD_MIN_RANGE_M` | `0.24` | the guard stops with obstacles at least this far from the LiDAR |
| `PLAN_MARGIN_M` / `PLAN_SOFT_M` | `0.04` / `0.35` | hard side clearance / preferred extra distance from obstacles |
| `FOLLOW_TURN_KFF` / `FOLLOW_TURN_KI` | `0.115` / `0.0` | follower steering (half the effective track width; no integral on the Beast) |
| `AUTO_TURN_GAIN` | `0.10` | steering of the stock follower |
| `GUARD_ENABLED` | `True` | set `False` only for diagnosis |

---

## How It Works

### SLAM Pipeline

1. **Scan Acquisition:** Raw 360-degree distance readings are obtained from the YDLiDAR G4 and converted from polar (angle, distance) to Cartesian (x, y) coordinates, filtering out invalid readings outside the 0.15--8.0 m range.

2. **ICP Scan Matching:** Each new scan is aligned against the previous scan using the Iterative Closest Point (ICP) algorithm. A KD-Tree accelerates nearest-neighbour queries. The SVD-based Procrustes solution computes the optimal rigid-body transformation (translation + rotation) between consecutive scans.

3. **IMU Fusion:** The heading estimate from ICP is blended with the IMU's absolute yaw reading using a complementary filter (configurable weight via `IMU_ALPHA`), correcting for ICP drift over time.

4. **Occupancy Grid Mapping:** Each scan is projected into a global 2D occupancy grid using Bresenham ray-casting. Cells along each ray are marked as free (log-odds decremented), and the endpoint cell is marked as occupied (log-odds incremented). Log-odds are clamped to prevent over-confidence.

### Path Planning

The A\* planner operates on the occupancy grid with 8-connected movement. Obstacles are inflated by a configurable radius to ensure the planned path maintains safe clearance from walls and objects. If planning fails with inflation, the planner retries without inflation as a fallback.

### Path Tracking

Two controllers are available:

- **Rotate-and-Drive** (`nav.py`): Faces each waypoint by spinning in place, then drives straight to it. Simple and reliable.
- **Pure Pursuit** (`auto.py`): Computes smooth steering commands using a lookahead point on the planned path, allowing the rover to follow curved trajectories without stopping at each waypoint.

### Obstacle Avoidance

The proximity detector partitions the scan into four sectors (front, left, right, rear) and computes the minimum distance in each. Three alert levels are used:

- **Clear** (green): No obstacles within 0.30 m. Full speed.
- **Warning** (yellow): Obstacle within 0.30 m. Speed reduced to 40%.
- **Critical** (red): Obstacle within 0.12 m. Emergency stop, followed by escape manoeuvre (reverse or spin away from the closest obstacle).

### Phase 3 Internals

**SLAM v3.** Per LiDAR revolution: (1) drop invalid points, spikes and hits on the rover itself; (2) de-skew the scan with the integrated gyro yaw and the current body velocity; (3) predict the pose from the gyro and a constant-velocity model (zero when no motor command is active); (4) match the scan against a distance field of the occupancy map, coarse correlative search then Gauss-Newton; (5) gate the match; (6) fuse heading from gyro and match, keeping the prior along directions the match cannot observe (long corridors); (7) update the map from accepted frames only. A small online correction keeps the gyro scale within +/-15 % of its calibration.

**Timing.** The YDLiDAR SDK blocked all Python threads for ~95 ms once per scan, which bunched the IMU samples (applied up to 100 ms late) and caused rotated and doubled walls in the map. Running the reader in a separate process removed the stalls: the IMU now arrives evenly with 0 % bunched samples. The numba planner kernels also release the lock (`nogil`).

**Obstacle guard.** Every command passes through the guard. It sweeps the rover's footprint straight ahead (skid-steer rovers turn much less on curves than commanded, so the straight lane is the reliable prediction), estimates the real speed from the sent commands and the SLAM pose, and stops so that the obstacle is still at least 0.24 m from the LiDAR after braking. Points seen within 1.5 m are kept in an obstacle memory, so objects that disappear inside the blind zone still block; a remembered point is forgotten only when the LiDAR sees through that spot several scans in a row, or after a timeout. If no new scan arrives for 0.6 s, all motion is blocked.

**Planning and re-routing.** The clearance planner computes the distance to the nearest obstacle (map cells plus remembered points) for every cell. A path never comes closer than half the rover width plus a margin, prefers more room where there is space, costs extra in closed-in spots, and has its corners rounded only where the curve keeps the clearance. The current path is kept while it stays clear, so the route does not flicker. When the guard stops the rover or a new obstacle appears on the path, the rover re-plans immediately and turns in place toward the new route. If it is blocked on both sides, blocked again at the same spot after a re-route, or boxed in, it marks the gap as a dead end for 60 s, backs up 0.30 m with the rear checked, and plans another way.

**Path following.** Pure pursuit with a 0.6 m look-ahead. On the UGV Beast the steering is purely geometric (closed-loop tracks turn as commanded); on the open-loop WAVE ROVER an integral on the measured yaw rate made up for track slip.

---

## Project Structure

```
IAS/
├── .gitignore
├── requirements.txt
├── README.md
│
├── docs/
│   ├── Commands.txt               # Quick-reference commands
│   └── system description.txt     # Detailed system architecture notes
│
├── phase1_teleop/                 # Phase 1: Manual teleoperation & mapping
│   ├── LiDAR.py                   # Standalone SLAM with simulated/real LiDAR
│   ├── joy_rover_http.py          # ROS2 Xbox controller to rover HTTP bridge
│   └── joy_rover_launch.py        # ROS2 launch file for controller setup
│
├── phase2_autonomous/             # Phase 2: Autonomous navigation
│   ├── config.py                  # Centralised configuration
│   ├── slam.py                    # SLAM engine (ICP + occupancy grid + IMU fusion)
│   ├── nav.py                     # A* planner, path controllers, motor pool
│   ├── hybrid.py                  # Main entry: manual + click-to-navigate + SLAM
│   └── auto.py                    # Autonomous frontier-based exploration
│
└── phase3_onboard/                # Phase 3: On-board autonomy (Raspberry Pi)
    ├── main.py                    # Main entry: runtime, web / headless / sim modes
    ├── headless.py                # SSH console
    ├── gui.py                     # Desktop GUI (PC or Pi desktop)
    ├── gui_server.py              # GUI link server (port 8765)
    ├── config.py                  # Defaults
    ├── config_local.py            # Per-rover overrides (git-ignored)
    ├── rover_link.py              # UART link to the ESP32 (single writer, watchdog)
    ├── lidar.py                   # YDLiDAR reader
    ├── lidar_proc.py              # LiDAR reader in its own process
    ├── imu.py                     # Gyro parsing and yaw integration
    ├── slam/                      # SLAM v3 (engine, matcher, grid, preprocess)
    ├── nav/                       # planner, planner2, control, guard
    ├── web/                       # Browser UI (port 8080)
    └── tools/                     # replay, diagnose, gil_probe, imu_timing, beast_check, ...
```

---

## Acknowledgements

This project was completed as a group effort for the Intelligent and Autonomous Systems course.
