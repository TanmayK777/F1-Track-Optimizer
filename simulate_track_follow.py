# simulate_track_follow.py
import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81  # gravity (m/s^2)

def follow_track(
    track_path: str = "tracks/monza_track_fixed.json",
    steps: int = 800,
    dt: float = 0.05,
    mu: float = 1.2,
):
    """
    Simulate a car following a track centerline using a Stanley-style controller
    with curvature-based speed target. Saves figures to replay/.
    """

    # -------------------------------------------------------------------------
    # Load track and create car
    # -------------------------------------------------------------------------
    track = Track.from_json(track_path)
    car = BicycleModel(dt=dt)

    # Start pose aligned with centerline tangent at index 0
    t0 = track.tangent[0]
    yaw0_deg = float(np.degrees(np.arctan2(t0[1], t0[0])))
    x0, y0 = track.centerline[0]

    # If your lateral offset sign makes the car spiral, flip "+0.5" to "-0.5"
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0_deg, v=0.0)

    # -------------------------------------------------------------------------
    # Controller parameters (tune here)
    # -------------------------------------------------------------------------
    k_stanley = 0.0001   # lateral gain (Stanley term)
    k_heading = 2.0     # heading alignment gain
    lookahead_m = 9.0   # aim this far ahead along centerline
    base_speed = 90.0    # max cruise speed (m/s) before curvature cap
    kp_v = 0.55         # speed P-gain

    # Steering sign:
    # If the car spirals inward or steers the wrong way, toggle this between +1 and -1.
    STEER_SIGN = -1.0

    # -------------------------------------------------------------------------
    # Logs for plotting
    # -------------------------------------------------------------------------
    xs, ys = [], []
    offsets, h_errs, speeds = [], [], []

    # -------------------------------------------------------------------------
    # Main sim loop
    # -------------------------------------------------------------------------
    for _ in range(steps):
        pos = np.array([car.x, car.y])

        # nearest index and lookahead target
        i_near = TrackMath.nearest_index(track, pos)
        i_aim = TrackMath.index_with_lookahead(track, i_near, lookahead_m)

        # signed lateral offset at the aim index (positive = left of centerline)
        d = TrackMath.lateral_offset_at(track, pos, i_aim)

        # heading error in radians (car yaw - track tangent), wrapped to [-pi, pi)
        h_err = TrackMath.heading_error_rad(track, i_aim, car.yaw)

        # curvature-based speed cap (simple grip limit v_max = sqrt(mu*g/|kappa|))
        kappa = float(track.kappa[i_aim]) + 1e-6   # avoid divide-by-zero
        v_cap = np.sqrt(max(mu * G / abs(kappa), 1.0))
        v_tgt = min(base_speed, v_cap)

        # longitudinal control: simple P on speed error
        v_err = v_tgt - car.v
        accel_cmd = np.clip(kp_v * v_err, -1.0, 1.0)
        throttle = max(accel_cmd, 0.0)
        brake = max(-accel_cmd, 0.0)

        # Stanley steering:
        # delta = theta_e + atan(k * d / (v + eps))
        stanley_term = np.arctan2(k_stanley * d, car.v + 0.1)  # +0.1 to tame low-speed spikes
        steer_rad = STEER_SIGN * (k_heading * h_err + stanley_term)
        steer_deg = float(np.degrees(steer_rad))

        # apply controls and step physics
        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        x, y, yaw_deg, v = car.step()

        # log
        xs.append(x); ys.append(y)
        offsets.append(d)
        h_errs.append(np.degrees(h_err))
        speeds.append(v)

    # -------------------------------------------------------------------------
    # Save figures to replay/
    # -------------------------------------------------------------------------
    os.makedirs("replay_monza", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    tag = f"L{lookahead_m}_KS{int(k_stanley*100):02d}_KH{int(k_heading*100):02d}_V{int(base_speed)}_SS{int(STEER_SIGN)}"
    base_name = f"replay_monza/run_{timestamp}_{tag}"

    # Path figure
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(track.centerline[:, 0], track.centerline[:, 1], "k--", label="Centerline")
    ax.plot(xs, ys, "r-", lw=2, label="Car Path")
    ax.set_aspect("equal", "box")
    ax.legend()
    ax.set_title(f"Stanley Controller — {track.name}")
    ax.grid(True, ls=":")
    fig.tight_layout()
    fig.savefig(f"{base_name}_path.png", dpi=200)
    plt.close(fig)

    # Metrics figure
    fig2, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axs[0].plot(offsets); axs[0].set_ylabel("Offset (m)")
    axs[1].plot(h_errs);  axs[1].set_ylabel("Heading Err (°)")
    axs[2].plot(speeds);  axs[2].set_ylabel("Speed (m/s)"); axs[2].set_xlabel("Step")
    for a in axs:
        a.grid(True, ls=":")
    fig2.tight_layout()
    fig2.savefig(f"{base_name}_metrics.png", dpi=200)
    plt.close(fig2)

    # Save a small summary and raw logs (so folder mirrors original replay/ contents)
    summary_txt = f"{base_name}_summary.txt"
    with open(summary_txt, "w") as f:
        mo = float(np.mean(np.abs(offsets)))
        mh = float(np.mean(np.abs(h_errs)))
        mv = float(np.mean(speeds))
        f.write(f"{track.name}\nmean_offset={mo:.3f} m\nmean_heading={mh:.3f} °\nmean_speed={mv:.3f} m/s\n")

    # save raw logs (may be large) as JSON for later inspection
    logs = {
        "path_x": xs,
        "path_y": ys,
        "offsets": offsets,
        "heading_deg": h_errs,
        "speeds": speeds,
        "tag": tag,
    }
    with open(f"{base_name}_logs.json", "w") as f:
        json.dump(logs, f, indent=2)

    print(f"\nSaved:\n  {base_name}_path.png\n  {base_name}_metrics.png\n  {summary_txt}\n  {base_name}_logs.json")

if __name__ == "__main__":
    follow_track()
