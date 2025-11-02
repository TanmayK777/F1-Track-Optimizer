# cem_tuner.py
import os, time, json, argparse
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81

# -------------------- scoring --------------------
def score_run(offsets, h_errs_deg, speeds, target_v):
    if len(offsets) == 0:
        return -1e9
    mean_off = float(np.mean(np.abs(offsets)))
    mean_hdr = float(np.mean(np.abs(h_errs_deg)))
    mean_v   = float(np.mean(speeds))
    # higher is better (speed rewarded, error penalized)
    return ( + 0.50 * min(mean_v, target_v)    # reward going fast, cap at target
             - 2.00 * mean_off                 # penalize lateral deviation
             - 0.10 * mean_hdr )               # penalize heading error

# -------------------- one full simulation --------------------
def run_episode(track, params, steps=2500, dt=0.01):
    car = BicycleModel(dt=dt)
    car.wheelbase = 3.6
    car.max_steer = np.radians(18.0)
    car.max_accel = 10.0
    car.max_brake = -18.0
    car.max_speed = 100.0

    # start aligned, small offset, rolling
    t0 = track.tangent[0]
    yaw0 = np.degrees(np.arctan2(t0[1], t0[0]))
    x0, y0 = track.centerline[0]
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0, v=25.0)

    # unpack controller
    ks    = float(params["k_stanley"])
    kh    = float(params["k_heading"])
    la    = float(params["lookahead_m"])
    vset  = float(params["base_speed"])
    kp_v  = float(params["kp_v"])
    sign  = float(params.get("steer_sign", -1.0))

    mu_base = 1.6
    df_c    = 0.015    # downforce ~ v^2

    xs, ys, offs, herrs, speeds = [], [], [], [], []

    for _ in range(steps):
        pos   = np.array([car.x, car.y])
        i_near = TrackMath.nearest_index(track, pos)
        i_aim  = TrackMath.index_with_lookahead(track, i_near, la)

        d     = TrackMath.lateral_offset_at(track, pos, i_aim)
        h_err = TrackMath.heading_error_rad(track, i_aim, car.yaw)
        kappa = float(track.kappa[i_aim])

        # feed-forward from curvature + Stanley + heading
        delta_ff = np.arctan(car.wheelbase * kappa)
        stanley  = np.arctan2(ks * d, car.v + 1.0)
        steer    = sign * (kh * h_err + stanley + delta_ff)
        steer_deg = np.degrees(steer)

        # dynamic grip and curvature speed cap
        mu_eff = mu_base * (1.0 + df_c * car.v * car.v)
        v_cap  = np.sqrt(max(mu_eff * G / (abs(kappa) + 1e-9), 1.0))
        v_tgt  = min(vset, v_cap)

        a_cmd = np.clip(kp_v * (v_tgt - car.v), -1.0, 1.0)
        throttle = max(a_cmd, 0.0)
        brake    = max(-a_cmd, 0.0)

        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        x, y, yaw_deg, v = car.step()

        xs.append(x); ys.append(y)
        offs.append(d); herrs.append(np.degrees(h_err)); speeds.append(v)

    return {
        "path": (xs, ys),
        "offsets": offs,
        "h_errs_deg": herrs,
        "speeds": speeds,
        "score": score_run(offs, herrs, speeds, vset)
    }

# -------------------- CEM tuner --------------------
def cem_tune(
    track_path="tracks/oval.json",
    steps=2500, dt=0.01,
    # CEM hyperparams
    generations=6,      # number of CEM updates
    pop_size=24,        # candidates per generation
    elite_frac=0.25,    # top fraction to keep
    seed=42,
    save_dir="replay_highspeed"
):
    np.random.seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    track = Track.from_json(track_path)

    # Parameter vector: [k_stanley, k_heading, lookahead_m, base_speed, kp_v]
    # Initialize with your low-speed winners, but broad std to explore.
    mean = np.array([0.10, 1.5, 9.0, 90.0, 0.45], dtype=float)
    std  = np.array([0.10, 0.6, 4.0, 10.0, 0.12], dtype=float)

    bounds = np.array([
        [0.00005,  0.2],   # k_stanley
        [0.4,      3.5],   # k_heading
        [4.0,     36.0],   # lookahead_m
        [50.0,   100.0],   # base_speed (m/s)
        [0.15,     0.70],  # kp_v
    ])

    best = None
    history = []

    for g in range(generations):
        # sample population
        Z = np.random.randn(pop_size, mean.size)
        X = mean + Z * std
        # clamp to bounds
        for j in range(mean.size):
            X[:, j] = np.clip(X[:, j], bounds[j,0], bounds[j,1])

        # always include current mean as one candidate (elitism)
        X[0, :] = mean

        results = []
        for i in range(pop_size):
            ks, kh, la, bs, kv = X[i]
            params = dict(
                k_stanley=float(ks), k_heading=float(kh),
                lookahead_m=float(la), base_speed=float(bs),
                kp_v=float(kv), steer_sign=-1.0
            )
            res = run_episode(track, params, steps=steps, dt=dt)
            results.append((res["score"], params, res))

        # sort by score desc
        results.sort(key=lambda r: r[0], reverse=True)
        elites = results[:max(1, int(elite_frac * pop_size))]
        elite_mat = np.array([[e[1]["k_stanley"], e[1]["k_heading"], e[1]["lookahead_m"],
                               e[1]["base_speed"], e[1]["kp_v"]] for e in elites])

        # update mean/std from elites (CEM update)
        new_mean = elite_mat.mean(axis=0)
        new_std  = elite_mat.std(axis=0) + 1e-6  # keep >0

        # smoothing to avoid jumps
        beta = 0.7
        mean = beta * mean + (1 - beta) * new_mean
        std  = beta * std  + (1 - beta) * new_std

        # track best
        if best is None or results[0][0] > best[0]:
            best = results[0]

        # log gen summary
        history.append({
            "generation": g,
            "best_score": float(results[0][0]),
            "mean": [float(x) for x in mean],
            "std":  [float(x) for x in std],
            "elite_best_params": elites[0][1]
        })
        print(f"Gen {g}: best={results[0][0]:.3f} params={results[0][1]}")

    # save best plot + json
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(save_dir, f"cem_best_{ts}")

    xs, ys = best[2]["path"]
    fig, ax = plt.subplots(figsize=(8,7))
    ax.plot(track.centerline[:,0], track.centerline[:,1], "k--", label="Centerline")
    ax.plot(xs, ys, "r-", lw=2, label="Best Path")
    ax.set_aspect("equal","box"); ax.legend(); ax.grid(ls=":")
    ax.set_title(f"CEM Best | Score={best[0]:.2f}")
    fig.tight_layout(); fig.savefig(f"{base}.png", dpi=220); plt.show()

    out = {
        "best_score": float(best[0]),
        "best_params": best[1],
        "generations": history
    }
    with open(f"{base}.json","w") as f:
        json.dump(out, f, indent=2)

    print(f"\n✅ Saved:\n  {base}.png\n  {base}.json")
    print("🏁 Best params:", best[1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="tracks/oval.json")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite_frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cem_tune(
        track_path=args.track,
        steps=args.steps,
        dt=args.dt,
        generations=args.generations,
        pop_size=args.pop,
        elite_frac=args.elite_frac,
        seed=args.seed
    )

if __name__ == "__main__":
    main()
