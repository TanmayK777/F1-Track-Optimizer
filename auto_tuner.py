# auto_tuner.py
import os, time, json, itertools
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81

def clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x

def run_once(track, params, steps=2500, dt=0.01):
    """Run one simulation with given params and return performance metrics."""
    car = BicycleModel(dt=dt)
    car.wheelbase = 3.6
    car.max_steer = np.radians(18)
    car.max_accel = 10.0
    car.max_brake = -18.0
    car.max_speed = 95.0

    t0 = track.tangent[0]
    yaw0 = np.degrees(np.arctan2(t0[1], t0[0]))
    x0, y0 = track.centerline[0]
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0, v=20.0)

    k_stanley = params["k_stanley"]
    k_heading = params["k_heading"]
    kp_v      = params["kp_v"]
    base_speed = params["base_speed"]
    lookahead_m = params["lookahead_m"]

    xs, ys, offs, herr, vlog = [], [], [], [], []
    total_error = 0
    for _ in range(steps):
        pos = np.array([car.x, car.y])
        i_near = TrackMath.nearest_index(track, pos)
        i_aim  = TrackMath.index_with_lookahead(track, i_near, lookahead_m)

        d = TrackMath.lateral_offset_at(track, pos, i_aim)
        h_err = TrackMath.heading_error_rad(track, i_aim, car.yaw)
        kappa = float(track.kappa[i_aim])

        # simple curvature cap
        mu_eff = 1.6 * (1 + 0.015 * car.v * car.v)
        v_curve_max = np.sqrt(max(mu_eff * G / (abs(kappa) + 1e-9), 1.0))
        v_target = min(base_speed, v_curve_max)
        v_err = v_target - car.v

        accel_cmd = np.clip(kp_v * v_err, -1.0, 1.0)
        throttle = max(accel_cmd, 0.0)
        brake    = max(-accel_cmd, 0.0)

        stanley = np.arctan2(k_stanley * d, car.v + 1.0)
        steer_rad = -(k_heading * h_err + stanley)
        steer_deg = np.degrees(steer_rad)

        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        car.step()

        xs.append(car.x); ys.append(car.y)
        offs.append(d); herr.append(h_err); vlog.append(car.v)
        total_error += abs(d) + abs(h_err)*2.0  # weighted path error

    mean_offset = np.mean(np.abs(offs))
    mean_herr = np.mean(np.abs(np.degrees(herr)))
    mean_speed = np.mean(vlog)
    score = mean_speed / (1 + mean_offset + 0.1 * mean_herr)

    return {
        "score": score,
        "mean_offset": mean_offset,
        "mean_herr": mean_herr,
        "mean_speed": mean_speed,
        "path": (xs, ys)
    }

def tuner():
    os.makedirs("replay_highspeed_monza", exist_ok=True)
    track = Track.from_json("tracks/monza_track_fixed.json")

    # search grid
    k_stanleys = [0.05, 0.1, 0.2, 0.3]
    k_headings = [0.5, 1.0, 1.5, 2.0]
    lookaheads = [6.0, 9.0, 12.0, 15.0]
    base_speeds = [60.0, 80.0, 90.0]
    kp_vs = [0.3, 0.4, 0.5, 0.6]

    combos = list(itertools.product(k_stanleys, k_headings, lookaheads, base_speeds, kp_vs))
    print(f"🔍 Total runs: {len(combos)}")

    best = None
    results = []

    for i, (ks, kh, la, bs, kv) in enumerate(combos, start=1):
        params = dict(k_stanley=ks, k_heading=kh, lookahead_m=la, base_speed=bs, kp_v=kv)
        print(f"\n▶️ Run {i}/{len(combos)}: {params}")
        res = run_once(track, params)
        res.update(params)
        results.append(res)

        if best is None or res["score"] > best["score"]:
            best = res
            print(f"🌟 New best: {best['score']:.3f} (offset {best['mean_offset']:.2f} m, speed {best['mean_speed']:.1f} m/s)")

    # --- visualize best ---
    xs, ys = best["path"]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(track.centerline[:,0], track.centerline[:,1], "k--", label="Centerline")
    ax.plot(xs, ys, "r-", lw=2, label="Best Path")
    ax.set_aspect("equal", "box"); ax.legend(); ax.grid(ls=":")
    ax.set_title(f"Best Tune | Score={best['score']:.2f}")
    fig.tight_layout()

    ts = time.strftime("%Y%m%d_%H%M%S")
    path = f"replay_highspeed_monza/tuner_best_{ts}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    json.dump(results, open(f"replay_highspeed_monza/tuner_results_{ts}.json","w"), indent=2)
    print(f"\n✅ Saved all runs → replay_highspeed_monza/tuner_results_{ts}.json")
    print(f"🏁 Best parameters:\n{ {k:v for k,v in best.items() if k in ['k_stanley','k_heading','lookahead_m','base_speed','kp_v']} }")

if __name__ == "__main__":
    tuner()
