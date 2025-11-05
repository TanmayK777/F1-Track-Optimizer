# cem_tuner_multitrack.py
import os, time, json
import numpy as np
from cem_tuner import run_episode, score_run  # reuse from your existing file
from f1_env.track import Track

def multi_score(params, track_paths, steps=2500, dt=0.01):
    scores = []
    for tp in track_paths:
        track = Track.from_json(tp)
        res = run_episode(track, params, steps=steps, dt=dt)
        s = score_run(res["offsets"], res["h_errs_deg"], res["speeds"], params["base_speed"])
        scores.append(s)
    return float(np.mean(scores)), scores

def cem_multitrack(track_paths, generations=6, pop_size=24, elite_frac=0.25, steps=2500, dt=0.01, save_dir="replay_monza"):
    os.makedirs(save_dir, exist_ok=True)
    mean = np.array([0.10, 1.5, 9.0, 90.0, 0.45], dtype=float)
    std  = np.array([0.10, 0.6, 4.0, 10.0, 0.12], dtype=float)
    bounds = np.array([[0.00005,0.2],[0.4,3.5],[4.0,36.0],[50.0,100.0],[0.15,0.70]])

    best = None
    for g in range(generations):
        Z = np.random.randn(pop_size, 5)
        X = mean + Z * std
        for j in range(5): X[:,j] = np.clip(X[:,j], bounds[j,0], bounds[j,1])
        X[0,:] = mean

        results = []
        for i in range(pop_size):
            ks, kh, la, bs, kv = X[i]
            params = dict(k_stanley=float(ks), k_heading=float(kh), lookahead_m=float(la), base_speed=float(bs), kp_v=float(kv), steer_sign=-1.0)
            score_avg, per_track = multi_score(params, track_paths, steps=steps, dt=dt)
            results.append((score_avg, params, per_track))

        results.sort(key=lambda r: r[0], reverse=True)
        elites = results[:max(1,int(elite_frac*pop_size))]
        elite_mat = np.array([[e[1]["k_stanley"],e[1]["k_heading"],e[1]["lookahead_m"],e[1]["base_speed"],e[1]["kp_v"]] for e in elites])
        new_mean, new_std = elite_mat.mean(axis=0), elite_mat.std(axis=0)+1e-6
        mean = 0.7*mean + 0.3*new_mean
        std  = 0.7*std  + 0.3*new_std
        if best is None or results[0][0] > best[0]:
            best = results[0]
        print(f"Gen {g}: best_avg={results[0][0]:.3f} params={results[0][1]} per_track={np.round(results[0][2],2)}")

    ts = time.strftime("%Y%m%d_%H%M%S")
    outp = os.path.join(save_dir, f"cem_multi_{ts}.json")
    with open(outp, "w") as f:
        json.dump({"best_avg_score":best[0], "best_params":best[1], "per_track_scores":best[2]}, f, indent=2)
    print(f"\nSaved {outp}\nBest params: {best[1]}")

if __name__ == "__main__":
    tracks = [
    "tracks/monza_track_fixed.json",
        # add more files here:
        # "tracks/monza.json", "tracks/silverstone.json",
    ]
    cem_multitrack(tracks, generations=6, pop_size=24, steps=2500, dt=0.01)
