"""
Traditional controllers and tracking metrics for the Van de Vusse environment (task="tracking")
==============================================================================================
Used two ways:
  1. as BEHAVIOUR POLICIES that generate offline datasets (generate_vdv_dataset.py, dynamic mode);
  2. as the TRADITIONAL-CONTROLLER BASELINE a learned policy is compared against.

    python vdv_control.py        PI baseline on every operating point: tracking metrics

THE FOUR OPERATING POINTS
    Every setpoint between about 0.95 and 1.05 mol/L can be held at four dilution rates, named
    here by regime and side of the peak (lowest D first):
        cold_low   cool regime, left of the cold peak    steady-state gain dC_B/da > 0
        cold_high  cool regime, right of the cold peak   gain < 0
        hot_low    hot regime, left of the hot peak      gain > 0
        hot_high   hot regime, right of the hot peak     gain < 0
    The gain changes SIGN across each peak and the regimes differ in speed by about ten times
    (cool regime 1-2 h, hot regime minutes), so no single PI controller suits all four: each
    controller is designed for one branch. Its gains are designed once, at the nominal setpoint
    C_B = 1.00 mol/L, and kept for every setpoint (no gain scheduling). Across 0.93-1.06 mol/L
    the true gain differs from the design value by up to about 2x, mostly downwards (slower
    tracking near the peaks); its largest rise is 1.24x, on hot_high at 0.93.

THE PI DESIGN (automatic, once per branch, from experiments on the plant)
    The controller does not use the model equations. It learns what it needs from experiments on
    a copy of the plant, run through env.reset / env.step only, before any episode: calm
    conditions (no disturbances), measurement noise switchable (id_noise), a fixed seed.
    1. Steady-state map: hold a grid of actions across the branch (ID_MAP_STEP apart), each for
       ID_SETTLE_H, and average the measured C_B over the last ID_AVG_H. Interpolating it gives
       the operating-point action a0 for any setpoint, as an operator's operating chart would.
    2. Step test at the map's a0 for NOMINAL_SETPOINT: settle, step the action by ID_STEP, record
       C_B for ID_STEP_H, and fit by least squares a second-order model with inverse response:
           G(s) = K (-T0 s + 1) / ((tau1 s + 1)(tau2 s + 1)),   tau1 >= tau2.
    3. SIMC rules (Skogestad 2003): half rule, with the inverse-response time T0 as delay:
           tau = tau1 + tau2 / 2,   theta = max(T0 + tau2 / 2, dt)
       (at least one sample: the action is held for a step and C_B is read at its end; half a
       sample made the fast hot loops oscillate), tau_c = LAM x theta with LAM = 1 (SIMC's
       recommendation), Kc = tau / (K (tau_c + theta)) = tau / (2 K theta),
       tau_I = min(tau, 4 (tau_c + theta)) = min(tau, 8 theta). The gains are designed once,
       at NOMINAL_SETPOINT, and not rescheduled.
    4. Velocity form, feedback only: u_k = u_(k-1) + Kc (e_k - e_(k-1)) + Kc dt / tau_I e_k.
       The velocity form cannot wind up. The episode starts at the map's operating-point action
       for its first setpoint; after that there is no setpoint feedforward: a setpoint change acts
       only through the error (a proportional kick of Kc x the setpoint step, then integral action).
    5. Branch limits (ground truth, from the model's peaks and valley): u stays between the peak
       and the valley (or the action bound) that enclose its branch, as an operator would keep
       the flow on the right side of a peak. Without them a controller started in the other
       regime sees the opposite gain sign while the reactor changes over, and its integral action
       runs away (seen in testing: 0 % of setpoint segments settled on the cool branches).
    What the controller knows: its measurement of C_B and the setpoint (from the observation),
    its own past action and error, dt, its branch and the branch limits, and what the plant
    experiments told it. It does not use C_A, T, the true state, future setpoints, disturbances
    or the model parameters. operating_point and local_model below are exact, model-based
    references for analysis and for the open-loop "hold" operator; the PI does not use them.
    The controller reads C_B and the setpoint from the observation (measurement noise included),
    like a real loop. It manipulates the dilution rate only (1-MV).
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, curve_fit

import vdv_cstr_env as E
import vdv_model as M

BRANCHES = ("cold_low", "cold_high", "hot_low", "hot_high")
# tau_c = LAM x theta. SIMC's recommendation (Skogestad 2003) is tau_c = theta, i.e. LAM = 1.
LAM = 1.0
NOMINAL_SETPOINT = 1.0     # mol/L: the PI gains are designed here and not rescheduled

# Plant experiments for identification (hours and scaled-action units).
ID_NOISE_DEFAULT = 0.005   # measurement-noise std (scaled obs) when id_noise is on and the env has none
ID_SEED = 20261126         # fixed: the same plant experiments, and gains, on every run
ID_MAP_STEP = 0.02         # spacing of the steady-state map
ID_SETTLE_H = 6.0          # hold per map point, and before the step test (cool regime: 1-2 h)
ID_AVG_H = 1.0             # average the last hour of each hold
ID_STEP = 0.05             # step-test size: about 5x the noise in C_B on the slowest branch
ID_STEP_H = 8.0            # step-test record length


# --------------------------------------------------------------------------------------------
# Operating points and local models (cached: they depend only on parameters, TK and setpoint)
# --------------------------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _landscape(params, TK):
    """C_B against D on a fine log grid, computed once per parameter set and jacket temperature."""
    return M.landscape(TK, params, n=961)


@lru_cache(maxsize=4096)
def operating_point(params, TK, setpoint, branch):
    """The dilution rate (1/h) on `branch` whose steady state has C_B = setpoint."""
    Ds, cb, _ = _landscape(params, TK)
    f = cb - setpoint
    idx = np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)
    if len(idx) != 4:
        raise ValueError(f"setpoint {setpoint:.4f} mol/L has {len(idx)} operating points, not 4 "
                         f"(TK = {TK} K); keep setpoints inside about 0.95-1.05 mol/L")
    i = idx[BRANCHES.index(branch)]
    return float(brentq(lambda D: M.steady_state(D, TK, params)[1] - setpoint, Ds[i], Ds[i + 1], xtol=1e-10))


@lru_cache(maxsize=4096)
def local_model(params, TK, setpoint, branch, step=0.02):
    """(a0, K, tau, theta_ir): the scaled action at the operating point, the steady-state gain
    dC_B/da, the time constant (h) after the inverse response, and the inverse-response time (h:
    the last moment C_B is still on the wrong side of its start). Measured on the nonlinear model."""
    D0 = operating_point(params, TK, setpoint, branch)
    a0 = float(E.D_to_a(D0))
    cb = lambda a: M.steady_state(float(E.a_to_D(a)), TK, params)[1]
    K = (cb(a0 + step / 2) - cb(a0 - step / 2)) / step
    # Step response: from the operating point, raise a by `step` and follow C_B for 8 h.
    x0 = M.steady_state(D0, TK, params)
    D1 = float(E.a_to_D(a0 + step))
    t = np.linspace(0.0, 8.0, 3201)
    sol = solve_ivp(M.rhs, (0.0, 8.0), x0, args=(D1, TK, params), t_eval=t, method="LSODA", rtol=1e-8, atol=1e-10)
    r = (sol.y[1] - x0[1]) / (M.steady_state(D1, TK, params)[1] - x0[1])   # fraction of the final change
    reached = np.flatnonzero(r >= 0.632)
    i63 = reached[0] if len(reached) else len(t) - 1
    wrong = np.flatnonzero(r[:i63] <= 0)                 # still at or beyond the start, wrong way
    theta_ir = float(t[wrong[-1]]) if len(wrong) else 0.0
    return a0, float(K), max(float(t[i63]) - theta_ir, 0.01), theta_ir


@lru_cache(maxsize=64)
def branch_limits(params, TK, branch, margin=0.02):
    """Scaled-action interval of a branch: between the peak and valley (or bound) around it."""
    (dc, _), (dh, _) = M.optima(TK, params)
    dv, _ = M.valley(TK, params)
    ac, av, ah = (float(E.D_to_a(x)) for x in (dc, dv, dh))
    return {"cold_low": (-1.0, ac - margin), "cold_high": (ac + margin, av),
            "hot_low": (av, ah - margin), "hot_high": (ah + margin, 1.0)}[branch]


# --------------------------------------------------------------------------------------------
# Plant identification: what the PI learns from experiments on the plant
# --------------------------------------------------------------------------------------------
def plant_key(env):
    """What identifies the plant an env simulates (hashable, for caching the experiments)."""
    return (float(env.TK), float(env.dt))


def _plant(key, noise):
    """A fresh copy of the plant for experiments: calm (no disturbances), with measurement noise
    `noise` (std, scaled observation units), run far longer than an episode."""
    TK, dt = key
    env = E.VanDeVusseBimodalEnv(mode="dynamic", task="tracking", setpoint=NOMINAL_SETPOINT,
                                 TK=TK, dt=dt, x0="valley", n_steps=10**7, obs_noise=noise)
    env.reset(seed=ID_SEED)
    return env


def _hold(env, a, hours):
    """Hold action `a` for `hours`; returns the measured C_B (mol/L) after each step."""
    return np.array([float(env.obs_to_physical(env.step([a])[0])[1]) for _ in range(int(round(hours / env.dt)))])


@lru_cache(maxsize=64)
def steady_map(key, branch, noise):
    """(actions, mean measured C_B): the branch's steady states, measured on the plant by holding
    each action for ID_SETTLE_H and averaging the last ID_AVG_H. Swept from the valley side."""
    lo, hi = branch_limits(M.make_params(), key[0], branch)
    grid = np.arange(lo, hi + 1e-9, ID_MAP_STEP)
    if branch in ("cold_low", "hot_high"):               # their valley side is the high-D end
        grid = grid[::-1]
    env, n_avg = _plant(key, noise), int(round(ID_AVG_H / key[1]))
    cb = np.array([_hold(env, float(a), ID_SETTLE_H)[-n_avg:].mean() for a in grid])
    order = np.argsort(grid)
    return grid[order], cb[order]


def map_action(key, branch, noise, setpoint):
    """Operating-point action for `setpoint`, interpolated on the measured steady-state map.
    Several crossings (noise near the flat peak): take the one furthest from the peak. No
    crossing: the map point whose C_B is nearest."""
    a, cb = steady_map(key, branch, noise)
    f = cb - setpoint
    idx = np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) <= 0)
    if len(idx) == 0:
        return float(a[np.argmin(np.abs(f))])
    i = idx[0] if branch in ("cold_low", "hot_low") else idx[-1]   # peak at the high-a end for *_low
    if f[i] == f[i + 1]:
        return float(a[i])
    return float(a[i] + (a[i + 1] - a[i]) * f[i] / (f[i] - f[i + 1]))


def _step_model(t, Ks, tau1, r, q):
    """Change after a step, of Ks (-T0 s + 1) / ((tau1 s + 1)(tau2 s + 1)), with tau2 = r tau1
    (0 <= r < 1) and T0 = q tau1 (0 <= q <= 5). T0 is tied to tau1 because an inverse response
    much faster than the samples cannot be seen: fitted freely, T0 wandered to hours on the hot
    branches, whose dynamics take minutes."""
    tau2, T0 = max(r * tau1, 1e-9), q * tau1
    return Ks * (1 - (tau1 + T0) / (tau1 - tau2) * np.exp(-t / tau1)
                      + (tau2 + T0) / (tau1 - tau2) * np.exp(-t / tau2))


@lru_cache(maxsize=64)
def identify(key, branch, noise):
    """Step test on the plant at the map's operating point for NOMINAL_SETPOINT; least-squares
    fit of the second-order inverse-response model. Returns a dict (h, mol/L, scaled action)."""
    a0 = map_action(key, branch, noise, NOMINAL_SETPOINT)
    lo, hi = branch_limits(M.make_params(), key[0], branch)
    step = ID_STEP if a0 + ID_STEP <= hi else -ID_STEP   # stay inside the branch
    env, dt = _plant(key, noise), key[1]
    before = _hold(env, a0, ID_SETTLE_H)[-int(round(ID_AVG_H / dt)):]
    y = _hold(env, a0 + step, ID_STEP_H)
    t = dt * np.arange(1, len(y) + 1)                    # C_B is read at the end of each step
    # The start level is the measured pre-step average, not a fitted parameter: fitting it lets
    # the fit trade the final value against a large inverse response.
    y = y - before.mean()
    dy = y[-int(round(ID_AVG_H / dt)):].mean()
    best = None
    for tau1 in (0.02, 0.1, 0.5, 1.5):                   # several starts: hot regime minutes, cool hours
        for q in (0.0, 1.0):
            try:
                pars, _ = curve_fit(_step_model, t, y, p0=(dy, tau1, 0.3, q), maxfev=20000,
                                    bounds=([-np.inf, 0.005, 0.0, 0.0], [np.inf, 10.0, 0.95, 5.0]))
            except RuntimeError:
                continue
            sse = float(np.sum((_step_model(t, *pars) - y) ** 2))
            if best is None or sse < best[0]:
                best = (sse, pars)
    if best is None:
        raise RuntimeError(f"step-test fit failed on {branch}")
    Ks, tau1, r, q = best[1]
    tau2, T0 = r * tau1, q * tau1
    return {"a0": a0, "step": step, "K": float(Ks / step), "tau1": float(tau1), "tau2": float(tau2),
            "T0": float(T0), "noise": float(noise), "rms_residual": float(np.sqrt(best[0] / len(y)))}


# --------------------------------------------------------------------------------------------
# The PI controller
# --------------------------------------------------------------------------------------------
# A class because a controller has memory between steps: its last output and last error.
class PIController:
    """SIMC-tuned PI (tau_c = theta) on one operating-point branch, manipulating the dilution rate,
    designed from experiments on the plant (see the module docstring).

    branch    one of BRANCHES
    id_noise  True (default): the plant experiments see measurement noise, the env's obs_noise
              if it has one, else ID_NOISE_DEFAULT. False: noise-free experiments.
    """

    def __init__(self, branch, id_noise=True):
        if branch not in BRANCHES:
            raise ValueError(f"branch must be one of {BRANCHES}, got {branch!r}")
        self.branch, self.id_noise = branch, bool(id_noise)

    def design(self):
        """PI gains (Kc, tau_I) from the identified model, designed once at NOMINAL_SETPOINT."""
        m = self.identification
        tau = m["tau1"] + m["tau2"] / 2                  # SIMC half rule
        theta = max(m["T0"] + m["tau2"] / 2, self.env.dt)
        tau_c = LAM * theta
        Kc = tau / (m["K"] * (tau_c + theta))
        tau_i = min(tau, 4 * (tau_c + theta))
        return Kc, tau_i

    def operating_action(self, setpoint):
        """The action that holds `setpoint` at steady state, from the measured steady-state map."""
        return map_action(self.key, self.branch, self.noise, round(float(setpoint), 4))

    def reset(self, env, obs):
        """Start of an episode: fixed gains; start at the first setpoint's operating-point action."""
        if not env.tracking or env.manipulate_TK:
            raise ValueError("PIController needs task='tracking' with 1-MV (dilution rate only)")
        self.env = env
        self.key = plant_key(env)
        self.noise = (env.obs_noise if env.obs_noise > 0 else ID_NOISE_DEFAULT) if self.id_noise else 0.0
        self.identification = identify(self.key, self.branch, self.noise)
        self.lo, self.hi = branch_limits(env.params, env.TK, self.branch)   # ground truth, by choice
        phys = env.obs_to_physical(obs)
        self.sp = float(phys[3])
        self.Kc, self.tau_i = self.design()
        self.u = self.operating_action(self.sp)   # start: the action that holds the first setpoint
        self.e_prev = self.sp - float(phys[1])
        self.first = True

    def act(self, obs):
        """One control move from the current observation: returns the scaled action."""
        phys = self.env.obs_to_physical(obs)
        cb, sp = float(phys[1]), float(phys[3])
        e = sp - cb                          # a setpoint change enters through e only
        if self.first:
            self.first = False               # first move: hold the start action
        else:
            self.u += self.Kc * (e - self.e_prev) + self.Kc * self.env.dt / self.tau_i * e
        self.u = float(np.clip(self.u, self.lo, self.hi))   # stay on this branch's side of the peak
        self.e_prev = e
        return self.u


# --------------------------------------------------------------------------------------------
# Running episodes and scoring them
# --------------------------------------------------------------------------------------------
def run_episode(env, policy, seed, reset_policy=None):
    """One closed-loop episode. `policy(obs) -> action`; `reset_policy(env, obs)` is called after
    env.reset (a PIController's reset). Returns per-step arrays in physical units."""
    obs, info0 = env.reset(seed=seed)
    if reset_policy is not None:
        reset_policy(env, obs)
    log = {k: [] for k in ("cb", "setpoint", "a", "D", "reward", "T")}
    done = False
    while not done:
        a = policy(obs)
        obs, r, term, trunc, info = env.step([a])
        done = term or trunc
        log["cb"].append(info["state"][1]); log["T"].append(info["state"][2])
        log["setpoint"].append(info.get("setpoint", np.nan)); log["a"].append(float(np.atleast_1d(info["action_applied"])[0]))
        log["D"].append(info["D"]); log["reward"].append(r)
    return {k: np.array(v) for k, v in log.items()}


def tracking_metrics(cb, setpoint, a, dt, band=0.02):
    """Standard tracking measures for one episode.
    IAE, ISE       integral of |error| and error^2 over time (mol/L h, (mol/L)^2 h)
    effort         total variation of the scaled action, sum |a_k - a_(k-1)| (smoothness)
    settled        fraction of setpoint segments in which |error| ends inside band x setpoint
                   and stays there to the segment's end
    settling_h     mean time (h) from a setpoint change to entering the band for good, over the
                   segments that settle"""
    e = np.asarray(cb) - np.asarray(setpoint)
    seg_starts = np.r_[0, np.flatnonzero(np.diff(setpoint) != 0) + 1]
    seg_ends = np.r_[seg_starts[1:], len(e)]
    settled, times = [], []
    for s0, s1 in zip(seg_starts, seg_ends):
        inside = np.abs(e[s0:s1]) <= band * setpoint[s0]
        if inside[-1]:
            out = np.flatnonzero(~inside)
            first_in = 0 if len(out) == 0 else out[-1] + 1
            settled.append(True); times.append((first_in + 1) * dt)
        else:
            settled.append(False)
    return {"IAE": float(np.sum(np.abs(e)) * dt), "ISE": float(np.sum(e ** 2) * dt),
            "effort": float(np.sum(np.abs(np.diff(a)))), "settled": float(np.mean(settled)),
            "settling_h": float(np.mean(times)) if times else float("nan")}


def baseline(n_episodes=10, **env_kw):
    """The PI baseline: each branch's controller over the same evaluation episodes. Returns
    {branch: averaged tracking metrics + mean reward}."""
    # 6 h episodes with a setpoint change every 2 h: 3 setpoints per episode.
    env_args = {"mode": "dynamic", "task": "tracking", "x0": "transient", "n_steps": 120,
                "setpoint_hold": 2.0, **env_kw}
    env = E.VanDeVusseBimodalEnv(**env_args)
    out = {}
    for b in BRANCHES:
        pi = PIController(b)
        rows = []
        for ep in range(n_episodes):
            log = run_episode(env, pi.act, seed=100_000 + ep, reset_policy=pi.reset)
            rows.append({**tracking_metrics(log["cb"], log["setpoint"], log["a"], env.dt),
                         "mean_reward": float(log["reward"].mean())})
        out[b] = {k: (float(np.nanmean(v)) if np.any(np.isfinite(v)) else float("nan"))
                  for k in rows[0] for v in [np.array([r[k] for r in rows])]}
    return out


if __name__ == "__main__":
    p = M.make_params()
    key = (M.TK_NOMINAL, 0.05)
    print(f"Identified from plant experiments at C_B = {NOMINAL_SETPOINT:.2f} mol/L (TK 315 K, "
          f"noise {ID_NOISE_DEFAULT}), true local model in brackets:")
    for b in BRANCHES:
        m = identify(key, b, ID_NOISE_DEFAULT)
        a0, K, tau, th = local_model(p, M.TK_NOMINAL, NOMINAL_SETPOINT, b)
        print(f"  {b:9s} a0 {m['a0']:+.3f} ({a0:+.3f}) | K {m['K']:+.3f} ({K:+.3f}) mol/L | tau1 {m['tau1'] * 60:4.1f}"
              f" tau2 {m['tau2'] * 60:4.1f} T0 {m['T0'] * 60:4.1f} min (tau {tau * 60:4.1f}, inverse response {th * 60:4.1f})")
    print("\nPI baseline (lam = 1), 10 episodes of 6 h (3 setpoints, 2 h each) from transient starts:")
    for b, m in baseline().items():
        print(f"  {b:9s} mean reward {m['mean_reward']:8.3f} | IAE {m['IAE']:.3f} | settled {m['settled']:.0%}"
              f" | settling {m['settling_h']:.2f} h | effort {m['effort']:.2f}")
