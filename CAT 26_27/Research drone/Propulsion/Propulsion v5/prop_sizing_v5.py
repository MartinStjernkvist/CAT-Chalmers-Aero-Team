#%%
"""Propeller and motor sizing for a fixed-wing drone."""
import itertools
import numpy as np
import parameters_v5 as cfg

# Standard sea-level atmospheric and unit constants
pi = np.pi
inch = 0.0254       # [m/in]
mu_air = 1.81e-5    # Dynamic viscosity of air [Pa*s]
g = 9.81            # Gravitational acceleration [m/s^2]
rho = 1.225         # Sea-level air density [kg/m^3]


def drag_area(v):
    """Compute parasitic drag area Cd*A [m^2] using turbulent flat-plate skin friction."""
    Re = rho * v * cfg.MAC / mu_air
    cf = 0.455 / np.log10(Re) ** 2.58
    form_factor = 1 + 2 * cfg.THICKNESS_RATIO + 100 * cfg.THICKNESS_RATIO ** 4
    return cf * form_factor * cfg.S_WET * cfg.DRAG_MISC


def drag(v, m=cfg.M, n_motors=cfg.N_MOTORS):
    """Compute total airframe drag [N] (parasitic + elliptic induced drag) at airspeed v."""
    q = 0.5 * rho * v ** 2
    F_parasitic = q * (drag_area(v) + cfg.EXTRA_CDA_PER_MOTOR * (n_motors - 1))
    F_induced = (m * g) ** 2 / (q * pi * cfg.SPAN ** 2 * cfg.E_OSWALD)
    return F_parasitic + F_induced


def required_thrust(v, climb_deg=0, m=cfg.M, n_motors=cfg.N_MOTORS):
    """Compute total aircraft thrust [N] required for steady climb or level flight."""
    T = drag(v, m, n_motors) + m * g * np.sin(np.radians(climb_deg))
    return T


def propeller(D, P, RPM, v, n_blades=2, n_sections=30):
    """Solve Blade Element Momentum (BEM) equations for thrust [N] and torque [Nm]."""
    scalar = np.ndim(RPM) == 0
    RPM = np.atleast_1d(np.asarray(RPM, dtype=float))[:, None]
    R = D * inch / 2
    omega = RPM * pi / 30

    # Discretize blade radius (hub cutout 15% to tip 99%) and define chord/pitch distribution
    r = np.linspace(0.15 * R, 0.99 * R, n_sections)
    dr = r[1] - r[0]
    chord = cfg.CHORD_SCALE * R * (0.22 - 0.1 * r / R)
    blade_angle = np.arctan(P * inch / (2 * pi * r))
    sigma = n_blades * chord / (2 * pi * r)

    # Iteratively solve for axial (a) and swirl (a_swirl) induction factors
    a = np.zeros((len(RPM), n_sections))
    a_swirl = np.zeros((len(RPM), n_sections))
    for _ in range(50):
        v_axial = v * (1 + a)
        v_tang = omega * r * (1 - a_swirl)
        phi = np.arctan2(v_axial, v_tang)          # Inflow angle
        alpha = blade_angle - phi                  # Local angle of attack

        # Smooth blend between linear attached lift/drag and post-stall flat-plate model
        alpha_eff = alpha - cfg.ALPHA_0
        w = np.clip(1 - (np.abs(alpha_eff) - cfg.ALPHA_STALL) / 0.15, 0, 1)
        C_l_max = cfg.LIFT_SLOPE * cfg.ALPHA_STALL
        C_l = w * np.clip(cfg.LIFT_SLOPE * alpha_eff, -C_l_max, C_l_max) + (1 - w) * np.sin(2 * alpha)
        Re = rho * np.hypot(v_axial, v_tang) * chord / mu_air
        C_d = (cfg.C_D_0 + cfg.C_D_2 * np.minimum(C_l ** 2, C_l_max ** 2)) * (Re / cfg.RE_REF) ** cfg.RE_EXP \
             + (1 - w) * 2 * np.sin(alpha) ** 2

        # Project section lift/drag into thrust and torque directions
        C_T = C_l * np.cos(phi) - C_d * np.sin(phi)
        C_tau = C_l * np.sin(phi) + C_d * np.cos(phi)

        # Apply Prandtl tip-loss correction and under-relaxed momentum update
        tip_loss = 2 / pi * np.arccos(np.exp(-n_blades * (R - r) / (2 * r * np.maximum(np.sin(phi), 1e-3))))
        a_new = sigma * C_T / (4 * tip_loss * np.sin(phi) ** 2 - sigma * C_T + 1e-9)
        a_swirl_new = sigma * C_tau / (4 * tip_loss * np.sin(phi) * np.cos(phi) + sigma * C_tau)
        a_next = 0.7 * a + 0.3 * np.clip(a_new, -0.5, 2)
        a_swirl = 0.7 * a_swirl + 0.3 * np.clip(a_swirl_new, -0.5, 0.5)

        if np.max(np.abs(a_next - a)) < 1e-5:
            a = a_next
            break
        a = a_next

    # Integrate elemental thrust and torque across blade span
    w_rel_sq = (v * (1 + a)) ** 2 + (omega * r * (1 - a_swirl)) ** 2
    T = np.sum(0.5 * rho * w_rel_sq * n_blades * chord * C_T, axis=1) * dr
    tau = np.sum(0.5 * rho * w_rel_sq * n_blades * chord * C_tau * r, axis=1) * dr
    return (T[0], tau[0]) if scalar else (T, tau)


_CURVES = {}


def prop_curve(D, P, V):
    """Cached (rpm, thrust, torque) arrays at airspeed V (skipping windmilling RPMs)."""
    key = (D, P, V, rho, cfg.CHORD_SCALE, cfg.ALPHA_0, cfg.C_D_0, cfg.C_D_2)
    if key not in _CURVES:
        RPM_min = max(500, np.floor(30 * V / (P * inch) / 100) * 100)
        RPM = np.arange(RPM_min, 25001, 100)
        _CURVES[key] = (RPM, *propeller(D, P, RPM, V))
    return _CURVES[key]


def prop_operating_point(D, P, v, T_input):
    """Return (rpm, torque) giving `thrust` at airspeed `V`, or (None, None) if unreachable."""
    RPM, T, Q = prop_curve(D, P, v)
    if T_input < T[0] or T_input > T[-1]:
        return None, None
    RPM_interp = np.interp(T_input, T, RPM)
    tau_interp = np.interp(RPM_interp, RPM, Q)
    return RPM_interp, tau_interp


def motor_point(motor, RPM, tau):
    """DC motor model. Returns (current [A], throttle [-], battery power [W])."""
    KV, R, i_0 = motor[:3]
    I = tau * KV * pi / 30 + i_0
    U = RPM / KV + I * R
    THR = U / cfg.U_BATT_MIN
    P = U * I / cfg.ETA_ESC
    return I, THR, P


def full_throttle(D, P, v, motor, U_batt=cfg.U_BATT_MIN):
    """At 100% throttle and airspeed V, return (max thrust [N], motor current [A])."""
    KV, R, i_0 = motor[:3]
    RPM, T, Q = prop_curve(D, P, v)
    tau_motor = ((U_batt - RPM / KV) / R - i_0) * 30 / (pi * KV)
    excess = tau_motor - Q
    n = np.interp(0, -excess, RPM)
    T_interp = np.interp(n, RPM, T)
    I = (U_batt - n / KV) / R
    return T_interp, I 


def _phase_point(D, P, phase, v, m, n_motors, v_wind):
    """Single airspeed operating point for a phase, or None if unreachable."""
    if "distance" in phase:
        v_ground = v + v_wind if phase["leg"] == "out" else v - v_wind
        
        if v_ground < phase.get("min_ground", 0.5):
            return None
        duration = phase["distance"] / v_ground
    else:
        duration = phase["duration"]

    thrust = required_thrust(v, phase.get("climb", 0), m, n_motors) / n_motors
    RPM, torque = prop_operating_point(D, P, v, thrust)
    if RPM is None:
        return None
    eta_prop = thrust * v / (torque * RPM * pi / 30)
    return dict(V=v, duration=duration, thrust=thrust, rpm=RPM, torque=torque, eta=eta_prop)


def evaluate_prop(D, P, m=cfg.M, n_motors=cfg.N_MOTORS, v_wind=cfg.V_WIND):
    """Per-phase operating points of one prop. Returns None if thrust is unreachable."""
    v_stall = np.sqrt(m * g / (0.5 * rho * cfg.A_WING * cfg.C_L_MAX))
    points = {}
    for phase in cfg.PHASES:
        if phase.get("V") is not None:
            pt = _phase_point(D, P, phase, phase["V"], m, n_motors, v_wind)
            if pt is None:
                return None
            points[phase["name"]] = pt
        else:
            v_min = np.ceil(max(v_stall * 1.05, 1) / cfg.V_OPT_STEP) * cfg.V_OPT_STEP
            candidates = [
                pt for V in np.arange(v_min, cfg.V_OPT_MAX + 1e-9, cfg.V_OPT_STEP)
                if (pt := _phase_point(D, P, phase, float(V), m, n_motors, v_wind)) is not None
            ]
            if not candidates:
                return None
            points[phase["name"]] = dict(candidates=candidates)
    return points


def evaluate(D, P, motor_name, points, m=cfg.M, n_motors=cfg.N_MOTORS):
    """Mission energy, feasibility, and per-phase breakdown for one prop + motor."""
    motor = cfg.MOTORS[motor_name]
    motor_lim = min(motor[3], cfg.I_MAX_ESC)
    E, failures, phases = 0, [], {}

    if motor[4] is not None and cfg.CELLS_SERIES > motor[4]:
        failures.append("max S cells")
        
    
    def eval_point(p, THR_lim):
        I, THR, P = motor_point(motor, p["rpm"], p["torque"])
        I_batt = n_motors * P / cfg.U_BATT_MIN
        e = (n_motors * P + cfg.P_AVIONICS) * p["duration"] / 3600
        ok = (THR <= THR_lim and I <= motor_lim and I_batt <= cfg.I_LIM_BATT)
        return ok, {**p, "current": I, "throttle": THR,
                    "battery_current": I_batt, "power": n_motors * P, "energy": e}

    for name, p in points.items():
        THR_limit = cfg.THR_MAX_CLIMB if name == cfg.LAUNCH_PHASE else cfg.THR_MAX_CRUISE
        if "candidates" in p:
            evaluated = [eval_point(c, THR_limit) for c in p["candidates"]]
            valid = [ep for ok, ep in evaluated if ok]
            chosen = min(valid or [ep for _, ep in evaluated], key=lambda ep: ep["energy"])
        else:
            _, chosen = eval_point(p, THR_limit)

        if chosen["throttle"] > THR_limit:
            failures.append(f"{name} throttle")
        if chosen["current"] > motor_lim:
            failures.append(f"{name} motor current")
        if chosen["battery_current"] > cfg.I_LIM_BATT:
            failures.append(f"{name} battery current")

        E += chosen["energy"]
        phases[name] = chosen
    
    v_launch = points[cfg.LAUNCH_PHASE]["V"]
    T_climb = points[cfg.LAUNCH_PHASE]["thrust"]
    T_target = cfg.T_LAUNCH_MARGIN * T_climb
    T_max, I_max = full_throttle(D, P, v_launch, motor)

    if T_max >= T_target:
        RPM_req, q_req = prop_operating_point(D, P, v_launch, T_target)
        I_launch, _, P_launch = motor_point(motor, RPM_req, q_req)
        I_batt_launch = n_motors * P_launch / cfg.U_BATT_MIN
    else:
        failures.append("launch thrust")
        I_launch = I_max
        I_batt_launch = n_motors * I_max / cfg.ETA_ESC

    if I_launch > motor_lim:
        failures.append("launch motor current")
    if I_batt_launch > cfg.I_LIM_BATT:
        failures.append("launch battery current")

    # One-motor-out check
    oei_margin = None
    if n_motors > 1 and cfg.REQUIRE_ONE_MOTOR_OUT:
        T_one, I_one = full_throttle(D, P, cfg.OEI_SPEED, motor)
        oei_margin = T_one / (cfg.OEI_DRAG_FACTOR * drag(cfg.OEI_SPEED, m, n_motors))
        if oei_margin < 1:
            failures.append("one motor out thrust")
        if I_one > motor_lim:
            failures.append("one motor out current")
            
    if E > cfg.E_PACK * cfg.USABLE_BATT:
        failures.append("usable battery energy")
        
    return dict(prop=f"{D}x{P}", motor=motor_name, energy=E, ok=not failures, failures=failures,
                margin=T_max / T_climb, t_max=T_max, i_full=I_launch, i_batt=I_batt_launch,
                oei=oei_margin, phases=phases)


def run_sizing(m=cfg.M, n_motors=cfg.N_MOTORS, v_wind=cfg.V_WIND):
    """Evaluate all prop + motor combinations and rank feasible designs by mission energy."""
    results, unreachable = [], []
    for D, P in itertools.product(cfg.DIAMETERS, cfg.PITCHES):
        points = evaluate_prop(D, P, m, n_motors, v_wind)
        if points is None:
            unreachable.append(f"{D}x{P}")
            continue
        for motor_name in cfg.MOTORS:
            results.append(evaluate(D, P, motor_name, points, m, n_motors))

    results.sort(key=lambda r: (not r["ok"], round(r["energy"], 1)))
    feasible = [r for r in results if r["ok"]]
    E_min = feasible[0] if feasible else None
    recommended = None
    if feasible:
        close = [r for r in feasible if r["energy"] <= (1 + cfg.E_TOLERANCE) * E_min["energy"]]
        recommended = max(close, key=lambda r: r["margin"])
    return results, feasible, E_min, recommended, unreachable


def explain(D, P, motor_name, title):
    """Print phase-by-phase breakdown for one prop + motor configuration."""
    if motor_name not in cfg.MOTORS:
        print(f"\nMotor '{motor_name}' is not in MOTORS.")
        return
    points = evaluate_prop(D, P)
    if points is None:
        print(f"\n{D}x{P} cannot reach required thrust in all phases.")
        return

    r = evaluate(D, P, motor_name, points)
    names = [p["name"] for p in cfg.PHASES]
    ph = [r["phases"][n] for n in names]
    usable = cfg.E_PACK * cfg.USABLE_BATT
    v_stall = np.sqrt(cfg.M * g / (0.5 * rho * cfg.A_WING * cfg.C_L_MAX))

    print(f"\n{'=' * 74}\n{title}: {D:g}x{P:g} + {motor_name} ({cfg.N_MOTORS} motor(s))\n{'=' * 74}")
    print(f"{'Metric':<30}" + "".join(f"{n:>10}" for n in names))
    print(f"Stall: {v_stall:.1f} m/s | Launch thrust ({cfg.U_BATT_MIN:.1f} V): {cfg.N_MOTORS * r['t_max']:.1f} N "
          f"({r['margin']:.2f}x climb) | Peak current ({cfg.U_BATT_MIN:.1f} V): {r['i_full']:.0f} A/motor, {r['i_batt']:.0f} A batt")
    rows = [
        ("Airspeed [m/s]",          [p["V"] for p in ph], ".1f"),
        ("Duration [min]",          [p["duration"] / 60 for p in ph], ".1f"),
        ("Total thrust [N]",        [cfg.N_MOTORS * p["thrust"] for p in ph], ".2f"),
        ("Prop speed [rpm]",        [p["rpm"] for p in ph], ".0f"),
        ("Prop efficiency [%]",     [100 * p["eta"] for p in ph], ".1f"),
        ("Motor current [A]",       [p["current"] for p in ph], ".1f"),
        ("Throttle [%]",            [100 * p["throttle"] for p in ph], ".0f"),
        ("Battery power [W]",       [p["power"] for p in ph], ".0f"),
        ("Phase energy [Wh]",       [p["energy"] for p in ph], ".1f"),
    ]
    for label, vals, fmt in rows:
        print(f"{label:<30}" + "".join(f"{v:>10{fmt}}" for v in vals))

    verdict = "FITS" if r["energy"] <= usable else "EXCEEDS BATTERY"
    print(f"\nTotal energy: {r['energy']:.0f} / {usable:.0f} Wh usable ({verdict})")
    print(f"Stall speed: {v_stall:.1f} m/s | Launch thrust: {cfg.N_MOTORS * r['t_max']:.1f} N "
          f"({r['margin']:.2f}x climb) | Full-throttle current: {r['i_full']:.0f} A/motor, {r['i_batt']:.0f} A batt")
    if r["oei"] is not None:
        print(f"One-motor-out margin at {cfg.OEI_SPEED:.0f} m/s: {r['oei']:.2f}x")
    print("Limits:", ", ".join(r["failures"]) if r["failures"] else "All OK")


def main():
    usable = cfg.E_PACK * cfg.USABLE_BATT
    print(f"{cfg.N_MOTORS} motor(s) | {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P: "
          f"{cfg.E_PACK:.0f} Wh ({usable:.0f} Wh usable), {cfg.U_BATT_MIN:.1f} V loaded | Wind: {cfg.V_WIND} m/s")

    results, _, min_energy, recommended, unreachable = run_sizing()
    oei_col = cfg.N_MOTORS > 1 and cfg.REQUIRE_ONE_MOTOR_OUT
    phase_names = [p["name"] for p in cfg.PHASES]

    print(f"\n{'Prop':>6} {'Motor':>12} {'E[Wh]':>6} {'Tmax/T':>6} {'Ifull':>5} {'Ibat':>4}"
          + (f" {'OEI':>4}" if oei_col else "")
          + " | " + " ".join(f"{n[:6]:>6}" for n in phase_names) + " | fails")

    shown = results[:cfg.ROWS_TO_SHOW]
    if recommended and recommended not in shown:
        shown.append(recommended)

    for r in shown:
        thr = " ".join(f"{r['phases'][n]['throttle']:6.2f}" for n in phase_names)
        tag = (" <= MIN ENERGY" if r is min_energy else "") + (" <= RECOMMENDED" if r is recommended else "")
        oei = f" {r['oei']:4.2f}" if oei_col else ""
        print(f"{r['prop']:>6} {r['motor']:>12} {r['energy']:6.1f} {r['margin']:6.2f} {r['i_full']:5.0f} "
              f"{r['i_batt']:4.0f}{oei} | {thr} | {', '.join(r['failures']) or '-'}{tag}")

    if recommended:
        print(f"\nRecommended: {recommended['prop']} + {recommended['motor']} -> {recommended['energy']:.0f} Wh")
    else:
        print("\nNo feasible configuration found.")
    if unreachable:
        print("Unreachable thrust:", ", ".join(unreachable))

    target = cfg.SHOW_CONFIG or (
        (*map(float, recommended["prop"].split("x")), recommended["motor"]) if recommended else None
    )
    if target:
        explain(*target, "CHOSEN CONFIGURATION" if cfg.SHOW_CONFIG else "RECOMMENDED CONFIGURATION")


if __name__ == "__main__":
    main()