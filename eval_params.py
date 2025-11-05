# eval_params.py
import json, glob, os, time
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81

def run_episode(track, params, steps=2500, dt=0.01):
    car = BicycleModel(dt=dt)
    car.wheelbase = 3.6
    car.max_steer = np.radians(18.0)
    car.max_accel = 10.0
    car.max_brake = -18.0
    car.max_speed = 100.0

    t0 = track.tangent[0]
    yaw0 = np.degrees(np.arctan2(t0[1], t0[0]))
    x0, y0 = track.centerline[0]
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0, v=25.0)

    ks, kh = params["k_stanley"], params["k_heading"]
    la, bs, kv = params["lookahead_m"], params["base_speed"], params["kp_v"]
    sign = params.get("steer_sign", -1.0)

    offs, hdrs, vels, xs, ys = [], [], [], [], []
    mu_base, df_c = 1.6, 0.015

    for _ in range(steps):
        pos = np.array([car.x, car.y])
        i_near = TrackMath.nearest_index(track, pos)
        i_aim  = TrackMath.index_with_lookahead(track, i_near, la)

        d = TrackMath.lateral_offset_at(track, pos, i_aim)
        h = TrackMath.heading_error_rad(track, i_aim, car.yaw)
        kappa = float(track.kappa[i_aim])

        delta_ff = np.arctan(car.wheelbase * kappa)
        stanley  = np.arctan2(ks * d, car.v + 1.0)
        steer    = sign * (kh * h + stanley + delta_ff)
        steer_deg = np.degrees(steer)

        mu_eff = mu_base * (1.0 + df_c * car.v * car.v)
        v_cap  = np.sqrt(max(mu_eff * G / (abs(kappa) + 1e-9), 1.0))
        v_tgt  = min(bs, v_cap)

        a_cmd = np.clip(kv * (v_tgt - car.v), -1.0, 1.0)
        throttle, brake = max(a_cmd, 0.0), max(-a_cmd, 0.0)

        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        x, y, yaw_deg, v = car.step()

        xs.append(x); ys.append(y)
        offs.append(d); hdrs.append(np.degrees(h)); vels.append(v)

    mean_off = float(np.mean(np.abs(offs)))
    mean_hdr = float(np.mean(np.abs(hdrs)))
    mean_v   = float(np.mean(vels))
    return (xs, ys, offs, hdrs, vels, mean_off, mean_hdr, mean_v)

if __name__ == "__main__":
    os.makedirs("replay_highspeed_monza", exist_ok=True)
    latest = sorted(glob.glob("replay_highspeed_monza/cem_best_*.json"))[-1]
    with open(latest) as f:
        best = json.load(f)
    P = best["best_params"]

    tracks = [
        "tracks/monza_track_fixed.json",
        # add more: "tracks/monza.json", "tracks/silverstone.json", ...
    ]

    ts = time.strftime("%Y%m%d_%H%M%S")
    for tp in tracks:
        track = Track.from_json(tp)
        xs, ys, offs, hdrs, vels, mo, mh, mv = run_episode(track, P)

        base = f"replay_highspeed_monza/eval_{track.name}_{ts}"
        # path
        fig, ax = plt.subplots(figsize=(8,7))
        ax.plot(track.centerline[:,0], track.centerline[:,1], "k--", label="Centerline")
        ax.plot(xs, ys, "r-", lw=2, label="Path")
        ax.set_aspect("equal","box"); ax.grid(ls=":"); ax.legend()
        ax.set_title(f"{track.name} — mean_off={mo:.2f}m, mean_heading={mh:.1f}°, mean_v={mv:.1f}m/s")
        fig.tight_layout(); fig.savefig(base+"_path.png", dpi=220); plt.close(fig)

        # metrics
        fig2, axs = plt.subplots(3,1, figsize=(9,7), sharex=True)
        axs[0].plot(offs); axs[0].set_ylabel("Offset (m)"); axs[0].grid(ls=":")
        axs[1].plot(hdrs); axs[1].set_ylabel("Heading (°)"); axs[1].grid(ls=":")
        axs[2].plot(vels); axs[2].set_ylabel("Speed (m/s)"); axs[2].set_xlabel("Step"); axs[2].grid(ls=":")
        fig2.tight_layout(); fig2.savefig(base+"_metrics.png", dpi=220); plt.close(fig2)

        with open(base+"_summary.txt","w") as f:
            f.write(f"{track.name}\nmean_offset={mo:.3f} m\nmean_heading={mh:.3f} °\nmean_speed={mv:.3f} m/s\n")
        print(f"Saved eval for {track.name} → {base}_*.png")
