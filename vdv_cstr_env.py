"""
Bimodal Van de Vusse CSTR: the reinforcement-learning environment
=================================================================
The physics (equations, parameters, steady states) is in vdv_model.py. This file only turns it
into a Gymnasium task: which inputs the agent controls, how actions and observations are scaled,
the reward, episodes and starting states.

TASK
    Default (task="max_cb"): maximise C_B (mol/L). Reward = C_B at the end of each step.
    Optional (task="tracking", dynamic mode only): hold C_B at a setpoint that changes during the
    episode. Reward = -((C_B - setpoint) / error_scale)^2. Every setpoint from about 0.95 to
    1.05 mol/L can be held at FOUR operating points (two dilution rates in each regime), so
    controllers can reasonably head for different ones: multimodal data from a control problem.

    With the default jacket temperature (315 K), steady-state C_B has TWO peaks against the
    dilution rate D, separated by a deep valley (the peaks are tied: equal height):
      COLD peak  D ~  1.6 1/h, T ~ 356 K, C_B = 1.082   long residence time, slow kinetics
      HOT  peak  D ~ 38   1/h, T ~ 402 K, C_B = 1.082   short residence time, fast kinetics
      VALLEY     D ~  8.5 1/h, T ~ 401 K, C_B = 0.708
    Every steady state in the operating range is unique and stable (vdv_model.py checks this).
    The multimodality is in the OBJECTIVE, not in the plant dynamics.

    Why it exists: a policy that outputs ONE action per state (MSE behaviour cloning, a
    deterministic actor) either averages the two peaks, landing in the valley, or climbs the
    nearer one. A diffusion or flow policy can represent both. A discrete argmax (tabular
    Q-learning, DQN) has no trouble with two peaks in one dimension, so the fair comparison is
    against unimodal continuous policies.

OPTIONS (constructor arguments)
    mode           "steady"  one-step episodes; reward = steady-state C_B for the chosen inputs.
                             The episode TERMINATES after the step (terminated=True): a critic
                             must not bootstrap from the next state.
                   "dynamic" integrate the ODEs; one step = dt (3 min), one episode = n_steps
                             (120 = 6 h). The end is a time limit (truncated=True,
                             terminated=False): a critic SHOULD bootstrap there.
    manipulate_TK  False (default): 1 manipulated variable, D. The jacket stays at TK.
                   True: 2 manipulated variables, D and the jacket temperature, within TK_bounds.
    TK             jacket temperature in K (default 315). With manipulate_TK=False it is held
                   for the whole episode; with True it is the jacket temperature used to build
                   the "valley" start state.
    TK_bounds      (low, high) for the jacket temperature in K, 2-MV only. Default (280, 330):
                   inside it the two C_B ridges stay separate. Below about 255 K they merge, so a
                   gradient-based actor could climb from the cold mode to the global optimum.
                   Above about 330 K the cold peak leaves the D range.
    x0             "valley" (steady state at the valley D and TK), "random" (steady state of
                   random inputs, drawn with the reset seed) or an array [C_A, C_B, T].
    n_steps, dt    episode length and step length in hours (dynamic mode).
    normalise_o    scale observations to [-1, 1] (default True).
    normalise_a    actions in [-1, 1] (default True); otherwise physical units.

    The options below are for dynamic mode only, and all are OFF by default, so steady mode and
    the default dynamic task behave exactly as before (tests/test_vdv.py checks this).
    task           "max_cb" (default) or "tracking".
    setpoint       tracking: a fixed setpoint in mol/L, or None (default) for a random schedule:
                   a new setpoint drawn uniformly from setpoint_range every setpoint_hold hours.
    setpoint_range (low, high) in mol/L, default (0.95, 1.02): four operating points exist
                   for every setpoint, and the setpoints stay clear of the peaks, where the process gain
                   falls to zero and holding a setpoint becomes ill-posed.
    setpoint_hold  hours between random setpoint changes (default 2.0; the cool regime needs
                   1-2 h to settle).
    error_scale    tracking reward scale in mol/L (default 0.1): an error of 0.1 mol/L costs 1.
    move_penalty   weight on the squared change of the scaled action from one step to the next
                   (default 0). Realistic (actuator wear) and it removes the benefit of rapid
                   switching. When > 0 the previous action is added to the observation, because
                   the reward then depends on it (otherwise the problem would not be Markov).
    disturbance    None (default) or a dict of UNMEASURED, piecewise-constant disturbances,
                   redrawn every `hold` hours: {"T_feed_std": K, "cA0_rel_std": fraction,
                   "hold": h}. They act on the plant but are not in the observation, so a policy
                   must react to their effect: this is what makes feedback necessary.
    obs_noise      standard deviation of Gaussian measurement noise added to the scaled
                   C_A, C_B, T observations (default 0). info["state"] stays noise-free.
    x0="transient" a start partway through a transient: the steady state of random inputs,
                   then 0-2 h under other random inputs. Covers states between operating points.

INTERFACE (Gymnasium)
    observation    [C_A, C_B, T]. Scaling bounds: OBS_LO / OBS_HI for 1-MV (unchanged from
                   earlier versions, so existing datasets stay valid) and OBS_LO_2MV /
                   OBS_HI_2MV for 2-MV (T reaches 299 K with a cold jacket). Both cover the
                   transients seen under random switching, not only the steady states.
    action         1-MV: one number. With normalise_a=True it is in [-1, 1] and maps to D on a
                   LOG scale from 0.5 to 60 1/h (the peaks are a factor ~23 apart): cold peak
                   ~-0.51, valley ~+0.18, hot peak ~+0.81.
                   2-MV: [a_D, a_TK]; a_TK maps LINEARLY onto TK_bounds.
                   Out-of-range actions are clipped.
    observation    tracking adds the setpoint (scaled like C_B); move_penalty > 0 adds the
                   previous scaled action(s). Order: [C_A, C_B, T, (setpoint), (previous action)].
    reward         max_cb: C_B at the end of the step, mol/L, unscaled.
                   tracking: -((C_B - setpoint) / error_scale)^2, using the setpoint in force
                   during the step. Either task: minus move_penalty x (change of scaled action)^2.
    step()         returns obs, reward, terminated, truncated, info
    info           "state" raw [C_A, C_B, T] after the step; "D" (1/h) and "TK" (K) applied;
                   "action_applied" the action after clipping, in the units passed in (a float
                   for 1-MV, an array for 2-MV). Log this one in datasets.
                   tracking adds "setpoint" (in force during the step) and "error" (C_B -
                   setpoint); disturbances add "T_feed" and "cA0" in force during the step.
    env.settings   every constructor argument plus the full parameter set, as a plain dict.
                   Save it next to every dataset and result.

Run  python vdv_cstr_env.py  for a short demonstration of both modes. Physics checks:
python vdv_model.py. Tests (including a check that the default reproduces the pre-split numbers
exactly): python tests/test_vdv.py  or  pytest tests.
Needs numpy, scipy, gymnasium.
"""

import gymnasium as gym      # the RL environment interface (Env base class, Box spaces)
import numpy as np
from dataclasses import replace  # a copy of the frozen parameters with some values changed

import vdv_model as model    # all the physics: rhs, simulate, steady states, parameters
# Re-export these names so old scripts that did `from vdv_cstr_env import D_LO, Reactor, ...`
# keep working. noqa stops the linter flagging the ones not used in this file.
from vdv_model import D_HI, D_LO, TK_NOMINAL, Reactor  # noqa: F401  (re-exported)

# --------------------------------------------------------------------------------------------
# Names kept for scripts written against the single-file version (vdv_transitions.py,
# compare_vdv_rl.py, diffusion-ql/check_env.py). New code should use vdv_model directly.
# --------------------------------------------------------------------------------------------
_P = model.DEFAULT_PARAMS    # the default ("tied") parameter set; read-only copies below
K10, K20, E1, E2 = _P.k10, _P.k20, _P.E1, _P.E2
K30_PUB, E3_PUB, RHO_CP, CA0 = _P.k30_pub, _P.E3_pub, _P.rho_cp, _P.cA0
DH1, DH2, DH3, T_FEED, BETA, T_REF = _P.dH1, _P.dH2, _P.dH3, _P.T_feed, _P.beta, _P.T_ref
TK = TK_NOMINAL              # old module-level name for the nominal jacket temperature

# --------------------------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------------------------
# Observation bounds [C_A, C_B, T]. Observed under random switching:
#   1-MV (TK = 315 K):         C_A 0.03-4.29, C_B 0.03-1.39, T 330-424 K
#   2-MV (TK 280-330 K):       C_A 0.03-4.98, C_B 0.02-1.41, T 299-426 K
# Each bound is set a little outside the observed range, so normalised observations stay
# inside [-1, 1]. C_A can never exceed the feed concentration CA0, so that is its upper bound.
OBS_LO = np.array([0.0, 0.0, 320.0])
OBS_HI = np.array([CA0, 1.5, 430.0])
OBS_LO_2MV = np.array([0.0, 0.0, 290.0])     # lower T bound: a cold jacket cools the reactor more
OBS_HI_2MV = np.array([CA0, 1.5, 430.0])
TK_BOUNDS_DEFAULT = (280.0, 330.0)           # K, jacket temperature range in 2-MV mode
SETPOINT_RANGE_DEFAULT = (0.95, 1.02)        # mol/L, tracking: four operating points per setpoint


def a_to_D(a):
    """Scaled action in [-1, 1] -> dilution rate in 1/h (log scale)."""
    # (a + 1) / 2 maps [-1, 1] onto [0, 1]; D_LO * (D_HI/D_LO)^s then maps [0, 1] onto
    # [D_LO, D_HI] geometrically, so equal steps in a are equal ratios in D.
    # a = -1 -> 0.5 1/h, a = 0 -> sqrt(0.5 * 60) ~ 5.5 1/h, a = +1 -> 60 1/h.
    return D_LO * (D_HI / D_LO) ** ((np.clip(a, -1.0, 1.0) + 1.0) / 2.0)


def D_to_a(D):
    """Dilution rate in 1/h -> scaled action in [-1, 1]."""
    # The inverse of a_to_D: take logs to get s = log(D/D_LO) / log(D_HI/D_LO) in [0, 1],
    # then map back to [-1, 1] with 2s - 1. Not clipped, so a D outside the range gives |a| > 1.
    return 2.0 * np.log(np.asarray(D) / D_LO) / np.log(D_HI / D_LO) - 1.0


def a_to_TK(a, bounds=TK_BOUNDS_DEFAULT):
    """Scaled action in [-1, 1] -> jacket temperature in K (linear)."""
    lo, hi = bounds
    # Linear map: a = -1 -> lo, a = 0 -> midpoint, a = +1 -> hi.
    return lo + (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (hi - lo)


def TK_to_a(TK, bounds=TK_BOUNDS_DEFAULT):
    """Jacket temperature in K -> scaled action in [-1, 1]."""
    lo, hi = bounds
    # The inverse of a_to_TK (also unclipped).
    return 2.0 * (np.asarray(TK) - lo) / (hi - lo) - 1.0


# --------------------------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------------------------
# A class because Gymnasium requires one: it carries the reactor state between step() calls.
class VanDeVusseBimodalEnv(gym.Env):
    """Maximise C_B in a Van de Vusse CSTR whose C_B-versus-D curve has two peaks.
    Arguments are described in the module docstring (OPTIONS)."""

    metadata = {"render_modes": []}   # Gymnasium requires this; there is no rendering

    def __init__(self, mode="dynamic", x0="valley", n_steps=120, dt=0.05,
                 normalise_o=True, normalise_a=True,
                 manipulate_TK=False, TK=TK_NOMINAL, TK_bounds=TK_BOUNDS_DEFAULT,
                 task="max_cb", setpoint=None, setpoint_range=SETPOINT_RANGE_DEFAULT,
                 setpoint_hold=2.0, error_scale=0.1, move_penalty=0.0, disturbance=None,
                 obs_noise=0.0):
        # ---- validate arguments, so a bad configuration fails here and not mid-training ----
        if mode not in ("dynamic", "steady"):
            raise ValueError(f"mode must be 'dynamic' or 'steady', got {mode!r}")
        if task not in ("max_cb", "tracking"):
            raise ValueError(f"task must be 'max_cb' or 'tracking', got {task!r}")
        # The control-problem options exist only in dynamic mode. Refusing them in steady mode
        # (rather than ignoring them) guarantees steady mode is exactly as it was.
        dynamic_only = {"task": task != "max_cb", "move_penalty": move_penalty != 0,
                        "disturbance": disturbance is not None, "obs_noise": obs_noise != 0,
                        "x0='transient'": isinstance(x0, str) and x0 == "transient"}
        if mode == "steady" and any(dynamic_only.values()):
            used = [k for k, v in dynamic_only.items() if v]
            raise ValueError(f"{', '.join(used)}: dynamic mode only")
        if task == "tracking":
            lo_sp, hi_sp = float(setpoint_range[0]), float(setpoint_range[1])
            if not 0 < lo_sp <= hi_sp:
                raise ValueError(f"setpoint_range must be (low, high) with 0 < low <= high, got {setpoint_range}")
            if not (setpoint_hold > 0 and error_scale > 0):
                raise ValueError("setpoint_hold and error_scale must be > 0")
        if move_penalty < 0 or obs_noise < 0:
            raise ValueError("move_penalty and obs_noise must be >= 0")
        if disturbance is not None:
            unknown = set(disturbance) - {"T_feed_std", "cA0_rel_std", "hold"}
            if unknown or float(disturbance.get("hold", 1.0)) <= 0:
                raise ValueError(f"disturbance takes T_feed_std, cA0_rel_std and hold > 0; got {disturbance}")
        if not (n_steps >= 1 and dt > 0):
            raise ValueError("n_steps must be >= 1 and dt > 0")
        lo_tk, hi_tk = float(TK_bounds[0]), float(TK_bounds[1])
        # The TK bounds only matter when TK is manipulated, so only check them then.
        if manipulate_TK and not lo_tk < hi_tk:
            raise ValueError(f"TK_bounds must be (low, high) with low < high, got {TK_bounds}")

        # ---- store the configuration (converted to plain Python types) ----
        self.mode, self.x0, self.n_steps, self.dt = mode, x0, int(n_steps), float(dt)
        self.normalise_o, self.normalise_a = bool(normalise_o), bool(normalise_a)
        self.manipulate_TK, self.TK, self.TK_bounds = bool(manipulate_TK), float(TK), (lo_tk, hi_tk)
        # The frozen physics parameters (tied peaks; the tilt options were removed).
        self.params = model.make_params()
        self.reactor = Reactor(params=self.params)   # kept: existing scripts call env.reactor.steady_state(D)
        # 2-MV uses wider observation bounds (lower T); 1-MV keeps the original ones.
        self.obs_lo, self.obs_hi = (OBS_LO_2MV, OBS_HI_2MV) if self.manipulate_TK else (OBS_LO, OBS_HI)
        # ---- control-problem options (dynamic mode; all off by default) ----
        self.task, self.setpoint = task, None if setpoint is None else float(setpoint)
        self.setpoint_range = (float(setpoint_range[0]), float(setpoint_range[1]))
        self.setpoint_hold, self.error_scale = float(setpoint_hold), float(error_scale)
        self.move_penalty, self.obs_noise = float(move_penalty), float(obs_noise)
        self.disturbance = None if disturbance is None else {
            "T_feed_std": float(disturbance.get("T_feed_std", 0.0)),
            "cA0_rel_std": float(disturbance.get("cA0_rel_std", 0.0)),
            "hold": float(disturbance.get("hold", 1.0))}
        self.tracking = task == "tracking"
        self.n_act = 2 if self.manipulate_TK else 1
        # Observation = [C_A, C_B, T] + setpoint (tracking) + previous scaled action(s) (move penalty).
        self.n_obs = 3 + int(self.tracking) + (self.n_act if self.move_penalty > 0 else 0)
        # The "valley" start state: find the valley D at jacket temperature self.TK, then the
        # steady state there. Computed once here because it is slow, and reused on every reset.
        D_valley = model.valley(self.TK, self.params)[0]
        self._x_valley = model.steady_state(D_valley, self.TK, self.params)
        # The scaled action that holds the valley state: the "previous action" at a valley start.
        self._a_valley = self._scaled_action(D_valley, self.TK)

        # ---- action space: 1 value (D) or 2 values (D, TK) ----
        n_act = 2 if self.manipulate_TK else 1
        if self.normalise_a:
            # Every action component lives in [-1, 1].
            self.action_space = gym.spaces.Box(-np.ones(n_act, np.float32), np.ones(n_act, np.float32))
        else:
            # Physical units: D in [D_LO, D_HI] 1/h and, for 2-MV, TK in TK_bounds K.
            # [:n_act] keeps only the D bound in 1-MV mode.
            lo = [D_LO, lo_tk][:n_act]
            hi = [D_HI, hi_tk][:n_act]
            self.action_space = gym.spaces.Box(np.array(lo, np.float32), np.array(hi, np.float32))
        # ---- observation space: [C_A, C_B, T], either scaled to [-1, 1] or in physical units ----
        # Extra entries: the setpoint in mol/L on C_B's scale, previous actions on [-1, 1].
        extra_lo = [OBS_LO[1]] * int(self.tracking) + [-1.0] * (self.n_obs - 3 - int(self.tracking))
        extra_hi = [OBS_HI[1]] * int(self.tracking) + [1.0] * (self.n_obs - 3 - int(self.tracking))
        self._obs_lo_full = np.concatenate([self.obs_lo, extra_lo])
        self._obs_hi_full = np.concatenate([self.obs_hi, extra_hi])
        if self.normalise_o:
            self.observation_space = gym.spaces.Box(-np.ones(self.n_obs, np.float32), np.ones(self.n_obs, np.float32))
        else:
            self.observation_space = gym.spaces.Box(self._obs_lo_full.astype(np.float32),
                                                    self._obs_hi_full.astype(np.float32))

        # ---- a JSON-friendly record of exactly how this environment was built ----
        # Saved next to datasets and results so any run can be reproduced.
        self.settings = {
            "env": "VanDeVusseBimodalEnv", "physics": "vdv_model.py",
            "mode": mode,
            # x0 is a string or an array; an array is turned into a list of floats for JSON.
            "x0": x0 if isinstance(x0, str) else [float(v) for v in x0],
            "n_steps": self.n_steps, "dt": self.dt,
            "normalise_o": self.normalise_o, "normalise_a": self.normalise_a,
            "manipulate_TK": self.manipulate_TK, "TK": self.TK, "TK_bounds": list(self.TK_bounds),
            "obs_lo": self.obs_lo.tolist(), "obs_hi": self.obs_hi.tolist(),
            "task": task, "setpoint": self.setpoint, "setpoint_range": list(self.setpoint_range),
            "setpoint_hold": self.setpoint_hold, "error_scale": self.error_scale,
            "move_penalty": self.move_penalty, "disturbance": self.disturbance,
            "obs_noise": self.obs_noise, "n_obs": self.n_obs,
            "params": model.params_dict(self.params),
        }

    # ---- scaling helpers ------------------------------------------------------------------
    def _obs(self):
        # The current state as the agent sees it (scaled if normalise_o).
        raw = self.state
        if self.tracking or self.move_penalty > 0:
            # Append the setpoint the agent must hold next, then the previous scaled action(s).
            extra = ([self._sp[min(self.k, self.n_steps - 1)]] if self.tracking else []) + (
                list(self._a_prev) if self.move_penalty > 0 else [])
            raw = np.concatenate([raw, extra])
        if self.normalise_o:
            # Linear map of [obs_lo, obs_hi] onto [-1, 1], element by element. Not clipped, so
            # a state outside the bounds shows up as a value beyond +-1 rather than being hidden.
            raw = 2 * (raw - self._obs_lo_full) / (self._obs_hi_full - self._obs_lo_full) - 1
        if self.obs_noise > 0:
            # Measurement noise on C_A, C_B and T only (in scaled units when normalise_o, else
            # in physical units); the setpoint and previous action are known exactly.
            raw = np.array(raw, float)
            raw[:3] += self.np_random.normal(0.0, self.obs_noise, 3)
        return np.asarray(raw, np.float32)   # float32, as the observation space declares

    def obs_to_physical(self, obs):
        """An observation -> the same entries in physical units ([C_A, C_B, T] in mol/L, mol/L, K,
        then the setpoint in mol/L and previous scaled actions, as present). Lets a controller
        read its measurement and setpoint from the observation, noise included."""
        o = np.asarray(obs, float)
        if self.normalise_o:
            o = (o + 1) / 2 * (self._obs_hi_full - self._obs_lo_full) + self._obs_lo_full
        return o

    def _scaled_action(self, D, TK):
        """Physical inputs -> the scaled action in [-1, 1] (1 or 2 values), whatever normalise_a
        is. Used for the move penalty and the previous-action observation."""
        a = [float(D_to_a(D))] + ([float(TK_to_a(TK, self.TK_bounds))] if self.manipulate_TK else [])
        return np.array(a)

    def _inputs(self, action):
        """Action as passed in -> (D, TK, action actually applied)."""
        # Accept a scalar, list or array of any shape, and flatten it to 1-D floats.
        a = np.asarray(action, float).reshape(-1)
        need = 2 if self.manipulate_TK else 1
        if a.size < need:
            raise ValueError(f"expected {need} action value(s), got {a.size}")
        if self.normalise_a:
            # Keep only the values needed (extras are ignored) and clip them into [-1, 1].
            a = np.clip(a[:need], -1.0, 1.0)
            D = float(a_to_D(a[0]))
            # In 1-MV mode the jacket is held at the fixed self.TK.
            TK = float(a_to_TK(a[1], self.TK_bounds)) if self.manipulate_TK else self.TK
        else:
            # Physical units: copy (so the caller's array is not modified), then clip each
            # component to its own range.
            a = a[:need].copy()
            a[0] = np.clip(a[0], D_LO, D_HI)
            if self.manipulate_TK:
                a[1] = np.clip(a[1], *self.TK_bounds)
            D = float(a[0])
            TK = float(a[1]) if self.manipulate_TK else self.TK
        # The clipped action, for logging: an array for 2-MV, a plain float for 1-MV.
        applied = a.copy() if self.manipulate_TK else float(a[0])
        return D, TK, applied

    # ---- Gymnasium API --------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        # Gymnasium's reset seeds self.np_random, the generator used for random starts below.
        super().reset(seed=seed)
        if isinstance(self.x0, str) and self.x0 == "valley":
            # Copy, so stepping does not alter the stored valley state.
            self.state = self._x_valley.copy()
            a_start = self._a_valley
        elif isinstance(self.x0, str) and self.x0 in ("random", "transient"):
            # Start at the steady state of random constant inputs, drawn uniformly in the scaled
            # action space (so D is uniform on a log scale).
            # D is drawn first, so a 1-MV run sees the same starts for the same seed as before.
            D = float(a_to_D(self.np_random.uniform(-1.0, 1.0)))
            TK = (float(a_to_TK(self.np_random.uniform(-1.0, 1.0), self.TK_bounds))
                  if self.manipulate_TK else self.TK)
            self.state = model.steady_state(D, TK, self.params)
            a_start = self._scaled_action(D, TK)
            if self.x0 == "transient":
                # Then 0-2 h under other random inputs: a state partway between operating points.
                D = float(a_to_D(self.np_random.uniform(-1.0, 1.0)))
                TK = (float(a_to_TK(self.np_random.uniform(-1.0, 1.0), self.TK_bounds))
                      if self.manipulate_TK else self.TK)
                self.state = model.simulate(self.state, D, TK, float(self.np_random.uniform(0.0, 2.0)), self.params)
                a_start = self._scaled_action(D, TK)
        elif isinstance(self.x0, str):
            # Any other string is a typo.
            raise ValueError(f"x0 must be 'valley', 'random', 'transient' or [C_A, C_B, T], got {self.x0!r}")
        else:
            # An explicit start state [C_A, C_B, T]; np.array makes a fresh copy. The inputs that
            # led there are unknown, so the "previous action" starts at 0 (mid-range).
            self.state = np.array(self.x0, float)
            a_start = np.zeros(self.n_act)
        self.k = 0                                  # step counter for the time limit
        self._a_prev = np.array(a_start, float)     # for the move penalty and its observation
        # Schedules for the whole episode, drawn AFTER the start state so that the default task
        # draws nothing extra: the same seed gives the same starts as before these options.
        if self.tracking:
            if self.setpoint is not None:
                self._sp = np.full(self.n_steps, self.setpoint)
            else:
                every = max(1, int(round(self.setpoint_hold / self.dt)))
                levels = self.np_random.uniform(*self.setpoint_range, -(-self.n_steps // every))
                self._sp = np.repeat(levels, every)[: self.n_steps]
        if self.disturbance is not None:
            every = max(1, int(round(self.disturbance["hold"] / self.dt)))
            n_lev = -(-self.n_steps // every)
            dT = self.np_random.normal(0.0, self.disturbance["T_feed_std"], n_lev)
            dc = np.clip(self.np_random.normal(0.0, self.disturbance["cA0_rel_std"], n_lev), -0.5, 0.5)
            self._T_feed = np.repeat(self.params.T_feed + dT, every)[: self.n_steps]
            self._cA0 = np.repeat(self.params.cA0 * (1 + dc), every)[: self.n_steps]
        # Gymnasium's reset returns (observation, info).
        return self._obs(), {"state": self.state.copy()}

    def step(self, action):
        D, TK, applied = self._inputs(action)       # decode and clip the action
        if self.mode == "steady":
            # Jump straight to the steady state for these inputs (the current state is ignored).
            self.state = model.steady_state(D, TK, self.params)
            terminated, truncated = True, False   # one decision: nothing follows, do not bootstrap
        else:
            k = self.k                            # index of this step in the episode schedules
            p = self.params
            if self.disturbance is not None:
                # The unmeasured disturbance in force during this step acts on the plant only.
                p = replace(p, T_feed=float(self._T_feed[k]), cA0=float(self._cA0[k]))
            # Hold D and TK for dt hours, integrating the ODEs from the current state.
            self.state = model.simulate(self.state, D, TK, self.dt, p)
            self.k += 1
            terminated = False
            truncated = self.k >= self.n_steps    # time limit, not a true terminal state
        # Raw (unscaled) state and the physical inputs, for logging and analysis.
        info = {"state": self.state.copy(), "D": D, "TK": TK, "action_applied": applied}
        if self.mode == "steady" or not (self.tracking or self.move_penalty > 0):
            reward = float(self.state[1])         # C_B in mol/L: the original task, unchanged
        else:
            if self.tracking:
                sp = float(self._sp[k])           # the setpoint in force during this step
                reward = -((self.state[1] - sp) / self.error_scale) ** 2
                info["setpoint"], info["error"] = sp, float(self.state[1] - sp)
            else:
                reward = float(self.state[1])
            # Move penalty on the change of the scaled action (0 unless move_penalty > 0).
            a_now = self._scaled_action(D, TK)
            reward -= self.move_penalty * float(np.sum((a_now - self._a_prev) ** 2))
            self._a_prev = a_now
            reward = float(reward)
        if self.mode == "dynamic" and self.disturbance is not None:
            info["T_feed"], info["cA0"] = float(self._T_feed[k]), float(self._cA0[k])
        return self._obs(), reward, terminated, truncated, info


# --------------------------------------------------------------------------------------------
# Demonstration: python vdv_cstr_env.py
# --------------------------------------------------------------------------------------------
if __name__ == "__main__":
    # Steady mode, 1-MV: the reward for three fixed actions (approximate scaled D of the cold
    # peak, the valley and the hot peak). Each is a whole one-step episode.
    env = VanDeVusseBimodalEnv(mode="steady")
    for name, a in (("cold peak", -0.51), ("valley", 0.16), ("hot peak", 0.77)):
        env.reset(seed=0)
        # step() returns (obs, reward, ...), so [1] is the reward, i.e. C_B.
        print(f"1-MV steady, {name:9s} a = {a:+.2f}: C_B = {env.step([a])[1]:.3f}")

    # Dynamic mode, 2-MV: start in the valley and hold the hot-peak D, with a_TK = 0 (the
    # middle of TK_bounds, 305 K by default), for the whole 6 h episode.
    env = VanDeVusseBimodalEnv(mode="dynamic", manipulate_TK=True)
    obs, _ = env.reset(seed=0)
    G, done = 0.0, False                          # G = sum of rewards (the return)
    while not done:
        obs, r, term, trunc, info = env.step([0.77, 0.0])
        G += r
        done = term or trunc                      # in dynamic mode only trunc ever ends it
    # Average C_B over the episode = return divided by the number of steps.
    print(f"2-MV dynamic, hot-peak D and TK = {info['TK']:.0f} K held for "
          f"{env.n_steps * env.dt:.0f} h from the valley: mean C_B = {G / env.n_steps:.3f}")
