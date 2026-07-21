# AI Track Project

This project explores a small autonomous driving simulation built around a simple race-track-following controller. The goal is to model a car navigating a track by combining geometry, control logic, and lightweight simulation.

I started this project because I wanted to understand how a vehicle could follow a centerline using classical control ideas rather than relying on a large machine learning setup. The project is intentionally hands-on: it focuses on the physics of motion, track geometry, and controller tuning in a way that is simple to read and experiment with.

## What this project does

The system loads a track definition from JSON, computes the centerline, curvature, and tangent directions, and then simulates a car moving around the track using a Stanley-style controller. The controller tries to reduce steering error and heading error while also regulating speed based on curvature.

This repository includes:

- a basic track-following simulator
- a controller tuning script for exploring parameter combinations
- a more advanced CEM-based tuning workflow for searching for better controller settings
- utilities for loading tracks and visualizing the results

## Why I built it

I built this project to explore how a vehicle can follow a path autonomously using control theory rather than relying on a complicated black-box approach. The core idea is to combine track geometry, vehicle dynamics, and feedback control in a simple environment where the behavior is easy to inspect and tune.

What interested me most was the challenge of translating a real-world control problem into something computationally simple but still meaningful. In this project, the car uses a Stanley-style controller to correct lateral error, while speed is regulated based on curvature and grip limits. That makes it a good example of how classical control methods can still be very effective in a simulation setting.

I’m also a big Formula 1 fan, and Monza is my favorite track. That passion was a big part of the motivation behind this project, because it made the whole idea of modeling high-speed cornering and race-track navigation feel much more personal and exciting.

## Project structure

- `simulate_track_follow.py` — simple end-to-end simulation that saves a path plot and metrics
- `auto_tuner.py` — grid search over controller parameters
- `cem_tuner.py` — cross-entropy method for tuning the controller
- `realtime_tuner.py` — online tuning workflow
- `f1_env/` — core environment logic, including track geometry and bicycle-model dynamics
- `tracks/` — JSON track definitions
- `replay_monza/` — example output images and logs produced by the simulation

## How to run it

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the main simulation

```bash
python simulate_track_follow.py
```

This will generate output images and logs in the `replay_monza/` directory.

### 3. Try the tuning scripts

```bash
python auto_tuner.py
python cem_tuner.py
```

## Requirements

The project uses:

- Python 3.10+
- NumPy
- Matplotlib

## Notes

This project is a personal exploration into control systems and simulation. It is not a production-grade autonomous driving platform, but it is a strong example of applied problem-solving, experimentation, and iterative improvement.

## Future ideas

Possible directions for this project include:

- adding more tracks
- comparing different controllers
- improving the tuning workflow
- visualizing lap performance more clearly
- turning the project into a more polished simulation tool
