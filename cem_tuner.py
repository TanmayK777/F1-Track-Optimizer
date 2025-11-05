# cem_tuner.py
import os, time, json, argparse
import numpy as np
import matplotlib
# use non-interactive backend so plots can be saved without a display (prevents Tk errors)
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81

# cem_tuner.py
import os, time, json, argparse
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81


# -------------------- scoring --------------------
def score_run(offsets, h_errs_deg, speeds, target_v, completed=False):
    if len(offsets) == 0:
        return -1e9
    mean_off = float(np.mean(np.abs(offsets)))
    mean_hdr = float(np.mean(np.abs(h_errs_deg)))
    mean_v   = float(np.mean(speeds))
    # Base score calculation - higher is better
    score = (+ 2.00 * min(mean_v, target_v)    # Even more reward for speed
            - 1.00 * mean_off                  # Further reduced penalty for deviation
            - 0.03 * mean_hdr)                 # Further reduced heading penalty
    # Massive completion bonus to strongly prioritize finishing laps
    if completed:
        score += 1000.0  # Much larger bonus for completing a lap
    return score


# -------------------- one full simulation --------------------
def run_episode(track, params, steps=6000, dt=0.01):
    """Run one episode and attempt to complete one lap.

    Returns a dict with keys: path, offsets, h_errs_deg, speeds, score, completed
    """
    car = BicycleModel(dt=dt)
    car.wheelbase = 3.6
    car.max_steer = np.radians(25.0)  # Even more steering angle
    car.max_accel = 20.0  # Much higher acceleration
    car.max_brake = -25.0  # Stronger brakes
    car.max_speed = 200.0  # Much higher max speed

    # start aligned, small offset, rolling
    t0 = track.tangent[0]
    yaw0 = np.degrees(np.arctan2(t0[1], t0[0]))
    x0, y0 = track.centerline[0]
    # start with an even higher initial speed
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0, v=60.0)

    # unpack controller
    ks    = float(params["k_stanley"])
    kh    = float(params["k_heading"])
    la    = float(params["lookahead_m"])
    vset  = float(params["base_speed"])
    kp_v  = float(params["kp_v"])
    sign  = float(params.get("steer_sign", -1.0))

    mu_base = 1.6
    df_c    = 0.015

    xs, ys, offs, herrs, speeds = [], [], [], [], []

    # starting along-track position
    i_start = TrackMath.nearest_index(track, np.array([car.x, car.y]))
    s_start = float(track.s[i_start])
    track_len = float(track.length)

    for step_idx in range(steps):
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

        try:
            car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
            x, y, yaw_deg, v = car.step()
        except Exception as e:
            # numerical error - abort this episode and return a very low score
            print(f"Simulation error in run_episode: {e}")
            return {
                "path": (xs, ys),
                "offsets": offs,
                "h_errs_deg": herrs,
                "speeds": speeds,
                "score": -1e6,
                "completed": False
            }

        xs.append(x); ys.append(y)
        offs.append(d); herrs.append(np.degrees(h_err)); speeds.append(v)

        # check lap completion by comparing along-track distance
        i_now = i_near
        s_now = float(track.s[i_now])
        if s_now >= s_start:
            dist_along = s_now - s_start
        else:
            dist_along = (track_len - s_start) + s_now

        # if we've traversed the full track length, consider lap complete
        # use full 100% to require a full lap
        if dist_along >= 1.0 * track_len:
            return {
                "path": (xs, ys),
                "offsets": offs,
                "h_errs_deg": herrs,
                "speeds": speeds,
                # include completed=True so scoring knows the lap was finished
                "score": score_run(offs, herrs, speeds, vset, completed=True),
                "completed": True
            }

    # episode ended without completing a lap
    return {
        "path": (xs, ys),
        "offsets": offs,
        "h_errs_deg": herrs,
        "speeds": speeds,
        "score": score_run(offs, herrs, speeds, vset, completed=False),
        "completed": False
    }


# -------------------- CEM tuner --------------------
def cem_tune(
    track_path="tracks/monza_track.json",
    steps=10000,
    dt=0.01,
    generations=6,
    pop_size=24,
    elite_frac=0.25,
    seed=42,
    save_dir="replay_monza",
):
    np.random.seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    track = Track.from_json(track_path)

    # Parameter vector: [k_stanley, k_heading, lookahead_m, base_speed, kp_v]
    mean = np.array([0.06, 2.0, 15.0, 150.0, 0.60], dtype=float)  # Much higher base speed, longer lookahead
    std  = np.array([0.06, 1.0, 8.0, 20.0, 0.20], dtype=float)    # Even wider exploration

    bounds = np.array([
        [0.00005,  0.4],   # k_stanley (even more aggressive correction)
        [0.4,      5.0],   # k_heading (more aggressive steering)
        [8.0,     50.0],   # lookahead_m (much longer lookahead for higher speeds)
        [80.0,   180.0],   # base_speed (m/s) (much higher speed range)
        [0.20,     1.00],  # kp_v (more aggressive speed control)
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
            # apply penalty for non-completions so CEM prefers candidates that finish a lap
            raw_score = float(res.get("score", -1e6))
            if not res.get("completed", False):
                adj_score = raw_score - 1e5
            else:
                adj_score = raw_score
            results.append((adj_score, params, res))

            # Save individual candidate plot and json for this generation (include completed/raw/adj)
            try:
                ts_i = time.strftime("%Y%m%d_%H%M%S")
                cand_base = os.path.join(save_dir, f"gen_{g:02d}_pop_{i:02d}_{ts_i}")
                pxs, pys = res["path"]
                plt.figure(figsize=(8,6))
                plt.plot(track.centerline[:,0], track.centerline[:,1], 'k--', linewidth=1)
                plt.plot(pxs, pys, 'b-', linewidth=1)
                plt.gca().set_aspect('equal')
                plt.title(f"Gen {g} Pop {i} | raw: {raw_score:.2f} adj: {adj_score:.2f} comp: {res.get('completed',False)}")
                plt.tight_layout()
                plt.savefig(f"{cand_base}.png", dpi=220)
                plt.close()

                cand_out = {
                    "generation": g,
                    "pop_index": i,
                    "raw_score": raw_score,
                    "adj_score": adj_score,
                    "completed": bool(res.get('completed', False)),
                    "params": params
                }
                with open(f"{cand_base}.json","w") as f:
                    json.dump(cand_out, f, indent=2)
            except Exception as e:
                print(f"Warning: could not save candidate output gen{g} pop{i}: {e}")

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
        
        # Save plot for this generation's best result
        ts = time.strftime("%Y%m%d_%H%M%S")
        gen_base = os.path.join(save_dir, f"gen_{g:02d}_best_{ts}")
        
        try:
            xs, ys = results[0][2]["path"]
            plt.figure(figsize=(8,7))
            plt.plot(track.centerline[:,0], track.centerline[:,1], "k--", label="Centerline")
            plt.plot(xs, ys, "r-", lw=2, label=f"Gen {g} Best Path")
            plt.gca().set_aspect("equal","box")
            plt.legend()
            plt.grid(ls=":")
            plt.title(f"Generation {g} Best | Score={results[0][0]:.2f}")
            plt.tight_layout()
            plt.savefig(f"{gen_base}.png")
            plt.close()
        except Exception as e:
            print(f"Warning: Could not save plot for generation {g}: {e}")

        # Save parameters for this generation
        gen_results = {
            "generation": g,
            "best_score": float(results[0][0]),
            "best_params": results[0][1],
            "all_scores": [float(r[0]) for r in results],
            "all_params": [r[1] for r in results]
        }
        with open(f"{gen_base}.json","w") as f:
            json.dump(gen_results, f, indent=2)

    # save best plot + json
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(save_dir, f"cem_best_{ts}")

    xs, ys = best[2]["path"]
    fig, ax = plt.subplots(figsize=(8,7))
    ax.plot(track.centerline[:,0], track.centerline[:,1], "k--", label="Centerline")
    ax.plot(xs, ys, "r-", lw=2, label="Best Path")
    ax.set_aspect("equal","box"); ax.legend(); ax.grid(ls=":")
    ax.set_title(f"CEM Best | Score={best[0]:.2f}")
    fig.tight_layout(); fig.savefig(f"{base}.png", dpi=220); plt.close(fig)

    out = {
        "best_score": float(best[0]),
        "best_params": best[1],
        "generations": history
    }
    with open(f"{base}.json","w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved:\n  {base}.png\n  {base}.json")
    print("Final Best params:", best[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="tracks/monza_track.json")
    ap.add_argument("--steps", type=int, default=10000)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="tracks/monza_track.json")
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
