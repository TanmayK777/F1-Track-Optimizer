import numpy as np

class BicycleModel:
    """
    Simple dynamic bicycle model for car motion on a 2D track.
    """

    def __init__(self, wheelbase=2.8, dt=0.02):
        # --- Basic vehicle parameters ---
        self.wheelbase = wheelbase       # distance between front and rear axles (meters)
        self.dt = dt                     # timestep for updates (seconds)

        # --- Vehicle state ---
        self.x = 0.0                     # x position
        self.y = 0.0                     # y position
        self.yaw = 0.0                   # heading angle (radians)
        self.v = 0.0                     # velocity (m/s)

        # --- Control inputs ---
        self.steering_angle = 0.0        # front wheel steering (radians)
        self.throttle = 0.0              # acceleration input [0, 1]
        self.brake = 0.0                 # brake input [0, 1]

        # --- Vehicle limits ---
        self.max_steer = np.radians(30)  # maximum steering angle (30 degrees)
        self.max_accel = 5.0             # maximum acceleration (m/s²)
        self.max_brake = -8.0            # maximum deceleration (m/s²)
        self.max_speed = 70.0            # top speed (m/s)

    def reset(self, x, y, yaw_deg, v=0.0):
        """Reset vehicle state."""
        self.x = x
        self.y = y
        self.yaw = np.radians(yaw_deg)
        self.v = v
        self.steering_angle = 0.0
        self.throttle = 0.0
        self.brake = 0.0

    def set_controls(self, throttle, brake, steer_deg):
        """Set control inputs with clamping."""
        self.throttle = np.clip(throttle, 0.0, 1.0)
        self.brake = np.clip(brake, 0.0, 1.0)
        self.steering_angle = np.clip(np.radians(steer_deg), -self.max_steer, self.max_steer)

    def step(self):
        """Advance the car's state by one timestep."""
        # Longitudinal acceleration
        accel = self.throttle * self.max_accel + self.brake * self.max_brake

        # Limit velocity
        self.v = np.clip(self.v + accel * self.dt, 0.0, self.max_speed)

        # Kinematic bicycle model equations
        beta = np.arctan(0.5 * np.tan(self.steering_angle))  # slip angle

        # Position update
        self.x += self.v * np.cos(self.yaw + beta) * self.dt
        self.y += self.v * np.sin(self.yaw + beta) * self.dt

        # Heading update
        self.yaw += (self.v / self.wheelbase) * np.sin(beta) * self.dt

        return self.x, self.y, np.degrees(self.yaw), self.v
