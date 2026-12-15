"""
Van de Vusse CSTR: physics only (no Gymnasium, no scaling, no rewards)
=====================================================================
Reactions          A -> B -> C      (B is the wanted product)
                   2A -> D          (side reaction)

State              x = [C_A, C_B, T]      mol/L, mol/L, K
Inputs             D   dilution rate F/V  1/h
                   TK  jacket temperature K
Time               hours

Model (non-isothermal, constant volume, jacket temperature imposed directly)

    dC_A/dt = D (C_A0 - C_A) - k1 C_A - k3 C_A^2
    dC_B/dt = -D C_B + k1 C_A - k2 C_B
    dT/dt   = D (T_feed - T) + beta (TK - T)
              - (k1 C_A dH1 + k2 C_B dH2 + k3 C_A^2 dH3) / (rho Cp)
    k_i     = k_i0 exp(-E_i / T)

Parameter status (state this in the report):
    Kinetics (k10, k20, E1, E2, k30, E3 published value), rho Cp, C_A0, dH2 and dH3 are the
    Klatt & Engell (1998) benchmark values. dH1, T_feed, beta and the nominal jacket
    temperature are MODIFIED to give two C_B peaks (published values in brackets in
    VdVParams). This is a purpose-built variant, not the published benchmark.
    The jacket temperature is imposed directly; the benchmark instead manipulates the
    coolant heat duty, with coolant dynamics in between. That is a modelling simplification.

The two C_B peaks are tied: E3 = E1, so the best achievable C_B is the same at every
    temperature and the two peaks are exactly equal. k30 is rescaled with E3 so that k3 keeps its
    published value at T_ref = 380 K. (Earlier versions offered "hot" and "cold" tilts, other
    E3 values that make one peak higher; they were removed and E3 is fixed.)

Everything here is a plain function of (state, inputs, params). Parameters live in one
frozen dataclass, so a run cannot change them by accident and every variant is explicit:
    p = make_params()                            # or make_params(beta=2.2)

Run  python vdv_model.py  for the physics checks: steady-state uniqueness and stability over
the operating range, the C_B peaks at fixed and at varying jacket temperature.
The environment that uses this model is vdv_cstr_env.py; tests are in tests/test_vdv.py.
"""

# asdict: dataclass -> dict; dataclass: the decorator; replace: copy a frozen dataclass with
# some fields changed (the only way to "modify" a frozen one).
from dataclasses import asdict, dataclass, replace

import numpy as np                      # array maths (exp, sqrt, grids, eigenvalues)
from scipy.integrate import solve_ivp   # ODE integrator used to step the reactor in time
from scipy.optimize import brentq       # bracketed 1-D root finder used for steady states

# --------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------
E1_PUB = 9758.3          # K, activation energy / R of A -> B (Klatt & Engell)
E3_PUB = 8560.0          # K, activation energy / R of 2A -> D (Klatt & Engell); used only to
                         # rescale k30. The model uses E3 = E1: k1 and k3 scale identically with
                         # T, so the two C_B peaks are equal ("tied").


# A class because the parameters travel together: one object, passed to every function, that
# cannot be changed after it is made (frozen). New variants are made with make_params().
@dataclass(frozen=True)
class VdVParams:
    k10: float = 1.287e12        # 1/h          A -> B
    k20: float = 1.287e12        # 1/h          B -> C
    k30_pub: float = 9.043e9     # L/(mol h)    2A -> D, published value (used at E3 = E3_pub)
    E1: float = E1_PUB           # K
    E2: float = 9758.3           # K
    E3: float = E1_PUB           # K            = E1: tied peaks (fixed; make_params refuses E3)
    E3_pub: float = E3_PUB       # K
    T_ref: float = 380.0         # K            k3 keeps its published value here for any E3
    rho_cp: float = 0.9342 * 3.01  # kJ/(L K)   density (kg/L) times heat capacity (kJ/(kg K))
    cA0: float = 5.1             # mol/L        feed concentration of A
    dH1: float = -20.0           # kJ/mol       MODIFIED (published +4.2)
    dH2: float = -11.0           # kJ/mol
    dH3: float = -41.85          # kJ/mol
    T_feed: float = 376.0        # K            MODIFIED (see the model docstring)
    beta: float = 2.0            # 1/h          MODIFIED, UA/(rho Cp V) (published about 30.8)

    # A property, not a field: k30 is always derived from E3, so it can never get out of step
    # with it.
    @property
    def k30(self):
        """Collision factor of 2A -> D, rescaled so that k3(T_ref) is the published value."""
        # Require k30 exp(-E3/T_ref) = k30_pub exp(-E3_pub/T_ref) and solve for k30.
        # When E3 = E3_pub the exponent is 0 and k30 = k30_pub.
        return self.k30_pub * np.exp((self.E3 - self.E3_pub) / self.T_ref)


DEFAULT_PARAMS = VdVParams()   # the parameter set; the default argument everywhere below
TK_NOMINAL = 315.0       # K, jacket temperature of the 1-MV design (MODIFIED; benchmark about 400 K)
D_LO, D_HI = 0.5, 60.0   # 1/h, operating range of the dilution rate


def make_params(**overrides):
    """The parameter set, with any field except E3 overridden by name, e.g. make_params(beta=2.2).
    E3 is fixed at E1 (tied peaks): the tilt options were removed."""
    if "E3" in overrides:
        raise ValueError("E3 is fixed at E1 (tied peaks); the tilt options were removed")
    # Copy the defaults with the named fields swapped in. replace() raises TypeError for a
    # misspelt field name, so a typo cannot be silently ignored.
    return replace(DEFAULT_PARAMS, **overrides)


def params_dict(p):
    """The parameter set as a plain dict, for saving next to datasets and results."""
    # asdict() only includes fields, so the derived k30 is added by hand (as a plain float,
    # not a numpy scalar, so it serialises cleanly to JSON).
    return {**asdict(p), "k30": float(p.k30)}


# --------------------------------------------------------------------------------------------
# Model equations
# --------------------------------------------------------------------------------------------
def rates(T, p=DEFAULT_PARAMS):
    """Rate constants k1, k2 (1/h) and k3 (L/(mol h)) at temperature T (K). Works on arrays."""
    # Arrhenius law k_i = k_i0 exp(-E_i / T) for each reaction (E_i already divided by R).
    return (p.k10 * np.exp(-p.E1 / T),    # k1: A -> B
            p.k20 * np.exp(-p.E2 / T),    # k2: B -> C
            p.k30 * np.exp(-p.E3 / T))    # k3: 2A -> D (second order, hence L/(mol h))


def rhs(t, x, D, TK=TK_NOMINAL, p=DEFAULT_PARAMS):
    """dx/dt for x = [C_A, C_B, T], in the signature solve_ivp expects (t is unused)."""
    ca, cb, T = x                     # unpack the state
    k1, k2, k3 = rates(T, p)          # rate constants at the current reactor temperature
    # Temperature rise rate from the reactions: each rate times its heat of reaction, divided
    # by rho Cp. The minus sign makes an exothermic reaction (dH < 0) heat the reactor.
    heat = -(k1 * ca * p.dH1 + k2 * cb * p.dH2 + k3 * ca**2 * p.dH3) / p.rho_cp
    # dC_A/dt: feed in minus outflow, minus A consumed by A -> B and by 2A -> D.
    return [D * (p.cA0 - ca) - k1 * ca - k3 * ca**2,
            # dC_B/dt: outflow (no B in the feed), plus B made from A, minus B lost to C.
            -D * cb + k1 * ca - k2 * cb,
            # dT/dt: feed at T_feed mixes in, heat exchange with the jacket, reaction heat.
            D * (p.T_feed - T) + p.beta * (TK - T) + heat]


def simulate(x0, D, TK=TK_NOMINAL, dt=0.05, p=DEFAULT_PARAMS):
    """Hold D and TK for dt hours from state x0; return the state at the end.
    Tight tolerances: LSODA, rtol 1e-7, atol 1e-9 (LSODA copes with the fast hot regime)."""
    # Integrate rhs from t = 0 to t = dt. args are passed to rhs after (t, x). LSODA switches
    # automatically between a non-stiff and a stiff method, which matters when the reactor is
    # hot and the reactions are fast.
    sol = solve_ivp(rhs, (0.0, dt), np.asarray(x0, float), args=(D, TK, p),
                    method="LSODA", rtol=1e-7, atol=1e-9)
    # Fail loudly rather than hand back a half-integrated state.
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    # sol.y has one column per output time; the last column is the state at t = dt.
    return sol.y[:, -1]


# --------------------------------------------------------------------------------------------
# Steady states
# --------------------------------------------------------------------------------------------
def steady_mass_balance(T, D, p=DEFAULT_PARAMS):
    """Steady C_A and C_B if the reactor were held at temperature T. Works on arrays.
    The C_A root of D (C_A0 - C_A) = k1 C_A + k3 C_A^2 is written in the form that does not
    lose precision when k3 is small (no difference of two nearly equal numbers)."""
    k1, k2, k3 = rates(T, p)
    s = k1 + D
    # Positive root of k3 C_A^2 + s C_A - D C_A0 = 0. The textbook form
    # (-s + sqrt(s^2 + 4 k3 D C_A0)) / (2 k3) is rearranged (multiply top and bottom by
    # s + sqrt(...)) into this one, which stays accurate as k3 -> 0 and gives C_A = D C_A0 / s.
    ca = 2.0 * D * p.cA0 / (s + np.sqrt(s**2 + 4.0 * k3 * D * p.cA0))
    # Steady C_B from 0 = -D C_B + k1 C_A - k2 C_B  =>  C_B = k1 C_A / (D + k2).
    return ca, k1 * ca / (D + k2)


def energy_residual(T, D, TK=TK_NOMINAL, p=DEFAULT_PARAMS):
    """dT/dt with C_A and C_B at their steady values for temperature T. Its roots in T are
    the steady states. Works on arrays."""
    # The two mass balances are solved exactly for a given T, which reduces the 3-equation
    # steady-state problem to a single equation in T.
    ca, cb = steady_mass_balance(T, D, p)
    # Reuse rhs and keep only its third entry, dT/dt.
    return rhs(0.0, [ca, cb, T], D, TK, p)[2]


def steady_states(D, TK=TK_NOMINAL, p=DEFAULT_PARAMS, T_range=(250.0, 520.0), n_grid=541):
    """All steady states [C_A, C_B, T] for constant inputs, coldest first.
    Method: scan the energy residual on a temperature grid (0.5 K by default), then refine
    every sign change with Brent's method. A list is returned so uniqueness can be checked;
    a root that only touches zero without crossing would be missed (not seen in this model)."""
    grid = np.linspace(*T_range, n_grid)       # 541 points over 250-520 K = 0.5 K spacing
    g = energy_residual(grid, D, TK, p)        # residual at every grid point in one call
    out = []
    # Indices i where g changes sign between grid[i] and grid[i + 1]: each such interval
    # brackets a root. Ascending i means the results come out coldest first.
    for i in np.flatnonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0):
        # Brent's method converges to the root inside the bracket, to within 1e-9 K.
        T = brentq(energy_residual, grid[i], grid[i + 1], args=(D, TK, p), xtol=1e-9)
        # Rebuild the full state [C_A, C_B, T] from the steady temperature.
        out.append(np.array([*steady_mass_balance(T, D, p), T]))
    return out


def steady_state(D, TK=TK_NOMINAL, p=DEFAULT_PARAMS):
    """The steady state for constant inputs. Raises if there is none or more than one, so a
    change of parameters that creates multiplicity cannot pass silently."""
    ss = steady_states(D, TK, p)
    # Exactly one root is the expected case; anything else is an error, not a guess.
    if len(ss) != 1:
        raise ValueError(f"expected one steady state at D = {D:.4g} 1/h, TK = {TK:.4g} K; found {len(ss)}")
    return ss[0]


def jacobian(x, D, TK=TK_NOMINAL, p=DEFAULT_PARAMS):
    """Jacobian of rhs with respect to x, by central differences."""
    x = np.asarray(x, float)
    J = np.zeros((3, 3))                 # J[i, j] = d(dx_i/dt) / d x_j
    for j in range(3):                   # one column per state variable
        e = np.zeros(3)
        # Perturb only x_j. The step is relative to |x_j| (floored at 1e-6 absolute) so it is
        # sensible for both concentrations (~1 mol/L) and temperature (~380 K).
        e[j] = 1e-6 * max(1.0, abs(x[j]))
        # Central difference: (f(x + e) - f(x - e)) / (2 e_j), error of order e_j^2.
        J[:, j] = (np.array(rhs(0, x + e, D, TK, p)) - np.array(rhs(0, x - e, D, TK, p))) / (2 * e[j])
    return J


def max_real_eigenvalue(x, D, TK=TK_NOMINAL, p=DEFAULT_PARAMS):
    """Largest real part of the Jacobian eigenvalues (1/h). Negative = locally stable."""
    # Linearised around x, small deviations grow or decay like exp(lambda t); if every
    # eigenvalue has a negative real part they all decay, so the steady state is stable.
    return float(np.linalg.eigvals(jacobian(x, D, TK, p)).real.max())


# --------------------------------------------------------------------------------------------
# The C_B landscape
# --------------------------------------------------------------------------------------------
def D_grid(n=241):
    """n dilution rates spaced evenly on a log scale over [D_LO, D_HI]."""
    # D_LO * (D_HI/D_LO)^s for s from 0 to 1: geometric spacing, so the range 0.5-60 1/h
    # (over two decades) is sampled evenly in log D. Equivalent to np.geomspace(D_LO, D_HI, n).
    return D_LO * (D_HI / D_LO) ** np.linspace(0.0, 1.0, n)


def landscape(TK=TK_NOMINAL, p=DEFAULT_PARAMS, n=241):
    """Steady-state C_B and T against D (log grid) at a fixed jacket temperature.
    Returns (D, C_B, T) arrays."""
    Ds = D_grid(n)
    # One steady state per D, stacked into an (n, 3) array with columns [C_A, C_B, T].
    # steady_state() raises if any D has multiple steady states, so the curve is single valued.
    ss = np.array([steady_state(D, TK, p) for D in Ds])
    return Ds, ss[:, 1], ss[:, 2]        # columns 1 and 2 are C_B and T


def optima(TK=TK_NOMINAL, p=DEFAULT_PARAMS, n=961):
    """Interior local maxima of steady-state C_B against D, as (D, C_B), coldest first."""
    Ds, cb, _ = landscape(TK, p, n)
    # A grid point is a local maximum if it is above both neighbours. cb[1:-1] are the interior
    # points, cb[:-2] their left and cb[2:] their right neighbours; +1 converts the index back
    # to the full array. The end points are never counted (hence "interior").
    i = np.flatnonzero((cb[1:-1] > cb[:-2]) & (cb[1:-1] > cb[2:])) + 1
    # Over the peak region the reactor gets hotter as D rises (the feed at T_feed = 376 K is
    # warmer than the jacket, and more feed means more reaction heat), so in increasing D
    # order the peaks run from the cold one to the hot one.
    return [(float(Ds[j]), float(cb[j])) for j in i]


def valley(TK=TK_NOMINAL, p=DEFAULT_PARAMS, n=961):
    """The lowest C_B between the first and last peak, as (D, C_B). Needs two peaks."""
    pk = optima(TK, p, n)
    if len(pk) < 2:
        raise ValueError(f"no valley: {len(pk)} interior peak(s) at TK = {TK} K")
    # Recompute the landscape on the same grid (optima() does not return it).
    Ds, cb, _ = landscape(TK, p, n)
    # Mask selecting the D values strictly between the first and the last peak.
    m = (Ds > pk[0][0]) & (Ds < pk[-1][0])
    # The minimum C_B in that window and the D where it occurs.
    return float(Ds[m][cb[m].argmin()]), float(cb[m].min())


def operating_points(cb_target, TK=TK_NOMINAL, p=DEFAULT_PARAMS, n=961):
    """Every dilution rate whose steady state has C_B = cb_target, lowest D first.
    Below both peaks there are four: two in the cool regime (either side of the cold peak) and
    two in the hot regime (either side of the hot peak). Each is a distinct state (different T
    and C_A), so a setpoint-tracking controller must pick one. Method: scan the landscape for
    sign changes of C_B - target, then refine each with Brent's method."""
    Ds, cb, _ = landscape(TK, p, n)
    f = cb - cb_target
    idx = np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)
    g = lambda D: steady_state(D, TK, p)[1] - cb_target
    return [float(brentq(g, Ds[i], Ds[i + 1], xtol=1e-10)) for i in idx]


# --------------------------------------------------------------------------------------------
# Kept for existing scripts (compare_vdv_rl.py, vdv_transitions.py, diffusion-ql/check_env.py)
# --------------------------------------------------------------------------------------------
# A class only because those scripts call Reactor().steady_state(D) etc. It holds one
# parameter set and forwards to the functions above; it adds no physics of its own.
class Reactor:
    def __init__(self, *, params=None):
        # Keyword-only, so an old Reactor(tilt) call fails loudly. A ready-made parameter set if
        # given, otherwise the default one.
        self.params = params if params is not None else make_params()
        # Exposed as attributes because the old scripts read reactor.E3 and reactor.k30.
        self.E3, self.k30 = self.params.E3, self.params.k30

    # Each method below just calls the module-level function with self.params filled in.
    def rates(self, T):
        return rates(T, self.params)

    def rhs(self, t, x, D, TK=TK_NOMINAL):
        return rhs(t, x, D, TK, self.params)

    def steady_states(self, D, TK=TK_NOMINAL):
        return steady_states(D, TK, self.params)

    def steady_state(self, D, TK=TK_NOMINAL):
        return steady_state(D, TK, self.params)

    # Note the old argument order (n before TK), kept so existing calls still work.
    def landscape(self, n=241, TK=TK_NOMINAL):
        return landscape(TK, self.params, n)

    def optima(self, TK=TK_NOMINAL):
        return optima(TK, self.params)

    def valley(self, TK=TK_NOMINAL):
        return valley(TK, self.params)


# --------------------------------------------------------------------------------------------
# Physics checks: python vdv_model.py
# --------------------------------------------------------------------------------------------
if __name__ == "__main__":
    # Check 1: at the nominal jacket temperature, report the C_B peaks, the valley between
    # them, the most steady states found at any D, and the worst stability.
    for p in (make_params(),):
        pk, (dv, cv) = optima(p=p), valley(p=p)          # peaks; valley (D, C_B)
        Ds = D_grid(241)
        # Should print 1: more than one steady state at some D means multiplicity.
        n_ss = max(len(steady_states(D, p=p)) for D in Ds)
        # Largest real eigenvalue over every 4th D (61 points, to save time). Should be < 0.
        worst = max(max_real_eigenvalue(steady_state(D, p=p), D, p=p) for D in Ds[::4])
        print(f"TK = {TK_NOMINAL:.0f} K: peaks "
              + ", ".join(f"D = {d:5.2f} 1/h, C_B = {c:.3f}" for d, c in pk)
              + f" | valley D = {dv:.2f}, C_B = {cv:.3f} | steady states per D: {n_ss}"
              + f" | max Re(eig) {worst:.2f} 1/h")

    # Check 2: how the peaks move when the jacket temperature (the second input) changes,
    # and that the steady state stays unique at each of those temperatures.
    print("\nC_B peaks against D at other jacket temperatures:")
    p = make_params()
    for TK in (280.0, 300.0, 315.0, 330.0):
        pk = optima(TK, p)
        n_ss = max(len(steady_states(D, TK, p)) for D in D_grid(121))
        print(f"  TK = {TK:.0f} K: " + ", ".join(f"D = {d:5.2f} (C_B = {c:.3f})" for d, c in pk)
              + f" | steady states per D: {n_ss}")
