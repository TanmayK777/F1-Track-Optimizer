# replay_highspeed.py
import os, time, json
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81

def clamp(x, lo, hi): 
    return lo if x < lo else hi if x > hi else x

def follow_track(
    track_path="tracks/monza_track_fixed.json",
    steps=4000,
    dt=0.01,
    mu_base=1.6,
    df_c=0.015,
    L=3.6,
):
    track = Track.from_json(track_path)
    car = BicycleModel(dt=dt)
    car.wheelbase = L
    car.max_steer = np.radians(18.0)
    car.max_accel = 10.0
    car.max_brake = -18.0
    car.max_speed = 95.0

    # Align with starting tangent
    t0 = track.tangent[0]
    yaw0 = np.degrees(np.arctan2(t0[1], t0[0]))
    x0, y0 = track.centerline[0]
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0, v=25.0)

    # --- Controller gains ---
    k_lat   = 0.20
    k_head  = 0.80
    steer_sign = -1.0
    steer_rate_deg = 260.0

    base_speed = 90.0
    kp_v       = 0.45

    # --- Dynamic lookahead ---
    LA_MIN, LA_MAX = 6.0, 32.0
    kappa_to_la    = 220.0

    # --- Corner preview braking ---
    preview_m = 60.0
    brake_gain = 0.020

    xs, ys, offs, herr, vlog, dlog = [], [], [], [], [], []
    last_steer_deg = 0.0

    for _ in range(steps):
        pos = np.array([car.x, car.y])
        i_near = TrackMath.nearest_index(track, pos)

        # Dynamic lookahead based on curvature
        kappa_here = float(abs(track.kappa[i_near])) + 1e-9
        lookahead_m = np.clip(LA_MAX - kappa_to_la * kappa_here, LA_MIN, LA_MAX)
        i_aim = TrackMath.index_with_lookahead(track, i_near, lookahead_m)

        # Lateral and heading error
        d = TrackMath.lateral_offset_at(track, pos, i_aim)
        h_err = TrackMath.heading_error_rad(track, i_aim, car.yaw)

        # Feed-forward + feedback steering
        kappa = float(track.kappa[i_aim])
        delta_ff = np.arctan(L * kappa)
        stanley = np.arctan2(k_lat * d, car.v + 1.0)
        delta_fb = k_head * h_err + stanley
        steer_rad = steer_sign * (delta_ff + delta_fb)
        steer_deg_cmd = np.degrees(steer_rad)

        # Steering rate limit
        max_step = steer_rate_deg * dt
        steer_deg = clamp(steer_deg_cmd,
                          last_steer_deg - max_step,
                          last_steer_deg + max_step)
        last_steer_deg = steer_deg

        # Speed target with dynamic downforce grip
        mu_eff = mu_base * (1.0 + df_c * car.v * car.v)
        v_curve_max = np.sqrt(max(mu_eff * G / (abs(kappa) + 1e-9), 1.0))
        v_target = min(base_speed, v_curve_max)

        # Corner preview for braking
        i_prev = TrackMath.index_with_lookahead(track, i_near, preview_m)
        kappa_prev = float(np.max(np.abs(track.kappa[min(i_near, i_prev):max(i_near, i_prev)+1])))
        v_prev_cap = np.sqrt(max(mu_eff * G / (kappa_prev + 1e-9), 1.0))
        v_target = min(v_target, v_prev_cap)

        # Throttle & brake control
        v_err = v_target - car.v
        accel_cmd = clamp(kp_v * v_err - brake_gain * max(0.0, car.v - v_prev_cap), -1.0, 1.0)
        throttle = max(accel_cmd, 0.0)
        brake    = max(-accel_cmd, 0.0)

        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        x, y, yaw_deg, v = car.step()

        xs.append(x)
        ys.append(y)
        offs.append(d)
        herr.append(np.degrees(h_err))
        vlog.append(v)
        dlog.append(steer_deg)

    # ===================== SAVE TO REPLAY_HIGHSPEED =====================
    os.makedirs("replay_highspeed_monza", exist_ok=True)
    tag = f"HS_v{int(base_speed)}_dt{int(dt*1000)}ms"
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = f"replay_highspeed_monza/run_{ts}_{tag}"

    # Path visualization
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(track.centerline[:, 0], track.centerline[:, 1], "k--", label="Centerline")
    ax.plot(xs, ys, "r-", lw=2, label="Car Path")
    ax.set_aspect("equal", "box")
    ax.legend()
    ax.grid(True, ls=":")
    ax.set_title(f"High-speed Controller — {track.name}")
    fig.tight_layout()
    fig.savefig(f"{base}_path.png", dpi=220)
    plt.close(fig)

    # Metrics visualization
    fig2, axs = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    axs[0].plot(offs)
    axs[0].set_ylabel("Offset (m)")
    axs[1].plot(herr)
    axs[1].set_ylabel("Head err (deg)")
    axs[2].plot(vlog)
    axs[2].set_ylabel("Speed (m/s)")
    axs[3].plot(dlog)
    axs[3].set_ylabel("Steer (deg)")
    axs[3].set_xlabel("Step")
    for a in axs:
        a.grid(True, ls=":")
    fig2.tight_layout()
    fig2.savefig(f"{base}_metrics.png", dpi=220)
    plt.close(fig2)

    # save summary and logs
    summary_txt = f"{base}_summary.txt"
    with open(summary_txt, "w") as f:
        mo = float(np.mean(np.abs(offs)))
        mh = float(np.mean(np.abs(herr)))
        mv = float(np.mean(vlog))
        f.write(f"{track.name}\nmean_offset={mo:.3f} m\nmean_heading={mh:.3f} °\nmean_speed={mv:.3f} m/s\n")

    logs = {
        "path_x": xs,
        "path_y": ys,
        "offsets": offs,
        "heading_deg": herr,
        "speeds": vlog,
        "steer_deg": dlog,
        "tag": tag,
    }
    with open(f"{base}_logs.json", "w") as f:
        json.dump(logs, f, indent=2)

    print(f"\n✅ High-speed replay saved:\n  {base}_path.png\n  {base}_metrics.png\n  {summary_txt}\n  {base}_logs.json")

if __name__ == "__main__":
    follow_track()
