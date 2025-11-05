# realtime_tuner.py
import os, time, math, copy
import numpy as np
import matplotlib.pyplot as plt

from f1_env.track import Track
from f1_env.track_math import TrackMath
from f1_env.bicycle_model import BicycleModel

G = 9.81

# ----------------------------- Utilities -----------------------------
def clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x
def deg(rad): return float(np.degrees(rad))
def rad(deg): return float(np.radians(deg))

def snapshot_car(car):
    # Minimal state needed to restart identical physics next step
    return dict(x=car.x, y=car.y, yaw=car.yaw, v=car.v)

def restore_car(car, state):
    car.x = state["x"]; car.y = state["y"]; car.yaw = state["yaw"]; car.v = state["v"]

def speed_cap_from_curvature(mu_base, df_c, v, kappa):
    # effective tire mu with downforce ~ v^2
    mu_eff = mu_base * (1.0 + df_c * v * v)
    return np.sqrt(max(mu_eff * G / (abs(kappa) + 1e-9), 1.0))

# Cost for a rollout (lower is better)
def rollout_cost(offsets, h_errs_deg, speeds, target_v):
    if len(offsets) == 0: 
        return 1e9
    mean_off = np.mean(np.abs(offsets))
    mean_hdr = np.mean(np.abs(h_errs_deg))
    mean_v   = np.mean(speeds)
    # Penalize offset & heading error; reward speed but softly
    return 2.0*mean_off + 0.1*mean_hdr - 0.02*min(mean_v, target_v)

# ----------------------------- Shadow rollout -----------------------------
def shadow_rollout(track, base_params, start_state, dt, horizon):
    """
    Simulate H steps from 'start_state' with a temporary BicycleModel and the
    given controller params. Returns the rollout cost.
    """
    # Temp car
    car = BicycleModel(dt=dt)
    car.wheelbase = base_params["L"]
    car.max_steer = rad(18.0)
    car.max_accel = 10.0
    car.max_brake = -18.0
    car.max_speed = 100.0
    restore_car(car, start_state)

    # Unpack params (these are the ones we are tuning around)
    ks   = base_params["k_stanley"]
    kh   = base_params["k_heading"]
    la   = base_params["lookahead_m"]
    kp_v = base_params["kp_v"]
    vset = base_params["base_speed"]
    sign = base_params["steer_sign"]
    mu_b = base_params["mu_base"]
    df_c = base_params["df_c"]
    L    = base_params["L"]

    offs, hdrs, vels = [], [], []

    for _ in range(horizon):
        pos = np.array([car.x, car.y])
        i_near = TrackMath.nearest_index(track, pos)
        i_aim  = TrackMath.index_with_lookahead(track, i_near, la)

        d = TrackMath.lateral_offset_at(track, pos, i_aim)
        h_err = TrackMath.heading_error_rad(track, i_aim, car.yaw)
        kappa = float(track.kappa[i_aim])

        # Feed-forward + Stanley+heading feedback (simple, fast)
        delta_ff = np.arctan(L * kappa)
        stanley  = np.arctan2(ks * d, car.v + 1.0)
        steer    = sign * (kh * h_err + stanley + delta_ff)
        steer_deg = deg(steer)

        # Speed target with curvature cap
        v_cap   = speed_cap_from_curvature(mu_b, df_c, car.v, kappa)
        v_tgt   = min(vset, v_cap)
        v_err   = v_tgt - car.v
        a_cmd   = clamp(kp_v * v_err, -1.0, 1.0)
        throttle = max(a_cmd, 0.0)
        brake    = max(-a_cmd, 0.0)

        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        car.step()

        offs.append(d)
        hdrs.append(deg(h_err))
        vels.append(car.v)

    return rollout_cost(offs, hdrs, vels, vset)

# ----------------------------- Online tuner sim -----------------------------
def run_with_online_tuning(
    track_path="tracks/monza_track_fixed.json",
    steps=2500,
    dt=0.01,
    # base physics
    L=3.6, mu_base=1.6, df_c=0.015,
    # initial controller params (your low-speed winners as a start point)
    k_stanley=0.0001, k_heading=2.0, lookahead_m=9.0, base_speed=90.0, kp_v=0.55,
    steer_sign=-1.0,
    # tuner settings
    adapt_interval=25,     # how often to retune (steps)
    horizon=60,            # short shadow horizon (steps)
    num_candidates=10,     # perturbations each adaptation
    sigma={"k_stanley":0.15, "k_heading":0.2, "lookahead_m":2.0, "base_speed":5.0, "kp_v":0.05},
    alpha=0.4,             # learning rate toward the best candidate
    save_dir="replay_highspeed_monza",
):
    os.makedirs(save_dir, exist_ok=True)

    # --- Load track, car ---
    track = Track.from_json(track_path)
    car = BicycleModel(dt=dt)
    car.wheelbase = L
    car.max_steer = rad(18.0)
    car.max_accel = 10.0
    car.max_brake = -18.0
    car.max_speed = 100.0

    # Start aligned and rolling a bit
    t0 = track.tangent[0]
    yaw0 = deg(np.arctan2(t0[1], t0[0]))
    x0, y0 = track.centerline[0]
    car.reset(x=x0, y=y0 - 0.5, yaw_deg=yaw0, v=25.0)

    # live params (mutable)
    P = dict(
        k_stanley=k_stanley, k_heading=k_heading, lookahead_m=lookahead_m,
        base_speed=base_speed, kp_v=kp_v, steer_sign=steer_sign,
        L=L, mu_base=mu_base, df_c=df_c
    )

    xs, ys, offs, herrs, vels, steer_logs = [], [], [], [], [], []
    param_trace = []

    last_steer_deg = 0.0
    steer_rate_deg = 260.0  # rate limit for realism

    for step in range(steps):
        pos = np.array([car.x, car.y])
        i_near = TrackMath.nearest_index(track, pos)
        i_aim  = TrackMath.index_with_lookahead(track, i_near, P["lookahead_m"])

        d     = TrackMath.lateral_offset_at(track, pos, i_aim)
        h_err = TrackMath.heading_error_rad(track, i_aim, car.yaw)
        kappa = float(track.kappa[i_aim])

        # steering: feed-forward + feedback with rate limit
        delta_ff = np.arctan(P["L"] * kappa)
        stanley  = np.arctan2(P["k_stanley"] * d, car.v + 1.0)
        steer_cmd_rad = P["steer_sign"] * (P["k_heading"] * h_err + stanley + delta_ff)
        steer_cmd_deg = deg(steer_cmd_rad)
        max_step = steer_rate_deg * dt
        steer_deg = clamp(steer_cmd_deg, last_steer_deg - max_step, last_steer_deg + max_step)
        last_steer_deg = steer_deg

        # speed control with curvature cap
        v_cap = speed_cap_from_curvature(P["mu_base"], P["df_c"], car.v, kappa)
        v_tgt = min(P["base_speed"], v_cap)
        v_err = v_tgt - car.v
        a_cmd = clamp(P["kp_v"] * v_err, -1.0, 1.0)
        throttle = max(a_cmd, 0.0)
        brake    = max(-a_cmd, 0.0)

        car.set_controls(throttle=throttle, brake=brake, steer_deg=steer_deg)
        x, y, yaw_deg, v = car.step()

        # logs
        xs.append(x); ys.append(y)
        offs.append(d); herrs.append(deg(h_err)); vels.append(v); steer_logs.append(steer_deg)
        if step % adapt_interval == 0 and step > 0:
            # ---------- ONLINE ADAPTATION ----------
            start_state = snapshot_car(car)
            base_cost = shadow_rollout(track, P, start_state, dt, horizon)
            best_params = None
            best_cost = base_cost

            for _ in range(num_candidates):
                cand = dict(P)  # copy
                # Gaussian perturbations with sensible bounds
                cand["k_stanley"]  = max(0.0, P["k_stanley"] * (1.0 + np.random.normal(0, sigma["k_stanley"])) + 1e-6)
                cand["k_heading"]  = np.clip(P["k_heading"] + np.random.normal(0, sigma["k_heading"]), 0.2, 3.5)
                cand["lookahead_m"]= np.clip(P["lookahead_m"] + np.random.normal(0, sigma["lookahead_m"]), 4.0, 40.0)
                cand["base_speed"] = np.clip(P["base_speed"] + np.random.normal(0, sigma["base_speed"]), 40.0, 100.0)
                cand["kp_v"]       = np.clip(P["kp_v"] + np.random.normal(0, sigma["kp_v"]), 0.1, 0.8)

                cost = shadow_rollout(track, cand, start_state, dt, horizon)
                if cost < best_cost:
                    best_cost, best_params = cost, cand

            if best_params is not None:
                # soft update toward best (avoids big jumps)
                for k in ["k_stanley","k_heading","lookahead_m","base_speed","kp_v"]:
                    P[k] = (1.0 - alpha) * P[k] + alpha * best_params[k]

            param_trace.append(dict(step=step, **{k:float(P[k]) for k in ["k_stanley","k_heading","lookahead_m","base_speed","kp_v"]}))

    # ---------------------- Save & Plot ----------------------
    os.makedirs("replay_highspeed_monza", exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join("replay_highspeed_monza", f"online_tune_{ts}")

    # path
    fig, ax = plt.subplots(figsize=(8,7))
    ax.plot(track.centerline[:,0], track.centerline[:,1], "k--", label="Centerline")
    ax.plot(xs, ys, "r-", lw=2, label="Car Path")
    ax.set_aspect("equal","box"); ax.legend(); ax.grid(ls=":")
    ax.set_title("Online Tuner — Path")
    fig.tight_layout(); fig.savefig(f"{base}_path.png", dpi=220); plt.show()

    # metrics
    fig2, axs = plt.subplots(4,1, figsize=(9,8), sharex=True)
    axs[0].plot(offs);       axs[0].set_ylabel("Offset (m)");       axs[0].grid(ls=":")
    axs[1].plot(herrs);      axs[1].set_ylabel("Head err (deg)");   axs[1].grid(ls=":")
    axs[2].plot(vels);       axs[2].set_ylabel("Speed (m/s)");      axs[2].grid(ls=":")
    axs[3].plot(steer_logs); axs[3].set_ylabel("Steer (deg)");      axs[3].set_xlabel("Step"); axs[3].grid(ls=":")
    fig2.tight_layout(); fig2.savefig(f"{base}_metrics.png", dpi=220); plt.show()

    # parameter evolution
    if param_trace:
        fig3, axs3 = plt.subplots(5,1, figsize=(9,9), sharex=True)
        s = [p["step"] for p in param_trace]
        axs3[0].plot(s, [p["k_stanley"] for p in param_trace]);  axs3[0].set_ylabel("k_stanley"); axs3[0].grid(ls=":")
        axs3[1].plot(s, [p["k_heading"] for p in param_trace]);  axs3[1].set_ylabel("k_heading"); axs3[1].grid(ls=":")
        axs3[2].plot(s, [p["lookahead_m"] for p in param_trace]);axs3[2].set_ylabel("lookahead_m"); axs3[2].grid(ls=":")
        axs3[3].plot(s, [p["base_speed"] for p in param_trace]); axs3[3].set_ylabel("base_speed"); axs3[3].grid(ls=":")
        axs3[4].plot(s, [p["kp_v"] for p in param_trace]);       axs3[4].set_ylabel("kp_v"); axs3[4].set_xlabel("Step"); axs3[4].grid(ls=":")
        fig3.tight_layout(); fig3.savefig(f"{base}_params.png", dpi=220); plt.show()

    print(f"\n✅ Saved:\n  {base}_path.png\n  {base}_metrics.png" + (f"\n  {base}_params.png" if param_trace else ""))
    print("\nFinal parameters:", {k: round(float(P[k]),4) for k in ['k_stanley','k_heading','lookahead_m','base_speed','kp_v']})

if __name__ == "__main__":
    run_with_online_tuning()
