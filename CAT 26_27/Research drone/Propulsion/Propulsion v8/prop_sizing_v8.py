#%%
"""Propeller and motor sizing for a fixed-wing SSRS rescue drone."""
import itertools
import numpy as np
import parameters_v8 as cfg

pi = np.pi
inch_to_m = 0.0254
mu_air = 1.81e-5
g = 9.81
rho = 1.225

from dataclasses import replace

def _get_airframe(airframe=None, m=None):
    af = cfg.ACTIVE_AIRFRAME if airframe is None else airframe
    return replace(af, m=float(m)) if m is not None else af


def drag_area(v, airframe=None):
    """Scale clean OpenVSP D/q [m^2] with Re^-0.2; keep excrescence drag Re-independent."""
    af = _get_airframe(airframe)
    return af.d_over_q * (v / af.v_ref_openvsp) ** -0.2 + af.d_over_q_extra


def load_factor(v, turn_radius=None):
    """Compute aerodynamic load factor n = 1/cos(bank) for a turn."""
    return np.hypot(1, v**2 / (g * turn_radius)) if turn_radius else 1


def drag(v, turn_radius=None, m=None, n_motors=None, airframe=None, climb_deg=0.0):
    """Compute total airframe drag [N] (parasitic + bank/climb-adjusted induced drag)."""
    af = _get_airframe(airframe, m)
    n_motors = cfg.N_MOTORS if n_motors is None else n_motors
    q = 0.5 * rho * v**2
    n_load = load_factor(v, turn_radius) * np.cos(np.radians(climb_deg))
    F_parasitic = q * (drag_area(v, af) + af.extra_cda_per_motor * (n_motors - 1))
    F_induced = (n_load * af.m * g)**2 / (q * pi * af.span**2 * af.e_oswald)
    return F_parasitic + F_induced


def required_thrust(v, climb_deg=0, turn_radius=None, m=None, n_motors=None, airframe=None):
    """Compute total aircraft thrust required for climb, turn, or level flight."""
    af = _get_airframe(airframe, m)
    return (
        drag(v, turn_radius, n_motors=n_motors, airframe=af, climb_deg=climb_deg)
        + af.m * g * np.sin(np.radians(climb_deg))
    )

def propeller(D, P, RPM, v, n_blades=2, n_sections=30):
    """Solve Blade Element Momentum equations for thrust and torque."""
    scalar = np.ndim(RPM) == 0
    RPM = np.atleast_1d(np.asarray(RPM, dtype=float))[:, None]
    n_rpm = len(RPM)

    R = D * inch_to_m / 2.0
    omega = RPM * (pi / 30.0)

    # Discretize blade and hoist all loop-invariant arrays
    r = np.linspace(0.15 * R, 0.99 * R, n_sections)
    dr = r[1] - r[0]
    chord = cfg.CHORD_SCALE * R * (0.22 - 0.1 * r / R)
    blade_angle = np.arctan(P * inch_to_m / (2.0 * pi * r))
    sigma = n_blades * chord / (2.0 * pi * r)

    C_l_max = cfg.LIFT_SLOPE * cfg.ALPHA_STALL
    C_l_max_sq = C_l_max * C_l_max
    tip_k = -n_blades * (R - r) / (2.0 * r)
    re_scale = rho * chord / (mu_air * cfg.RE_REF)
    omega_r = omega * r

    a = np.zeros((n_rpm, n_sections))
    a_swirl = np.zeros((n_rpm, n_sections))
    C_T = np.zeros((n_rpm, n_sections))
    C_tau = np.zeros((n_rpm, n_sections))
    w_rel_sq = np.zeros((n_rpm, n_sections))

    # Track only unconverged RPM rows so stalled points don't stall the whole batch
    active = np.arange(n_rpm)
    a_act, as_act, wr_act = a, a_swirl, omega_r

    for _ in range(50):
        v_axial = v * (1.0 + a_act)
        v_tang = wr_act * (1.0 - as_act)
        w2 = v_axial * v_axial + v_tang * v_tang
        w_rel = np.sqrt(np.maximum(w2, 1e-18))

        # Exact sin/cos from velocity components (eliminates 7 trig calls/iter)
        sin_phi = v_axial / w_rel
        cos_phi = v_tang / w_rel
        phi = np.arctan2(v_axial, v_tang)
        alpha = blade_angle - phi

        alpha_eff = alpha - cfg.ALPHA_0
        w = np.clip(1.0 - (np.abs(alpha_eff) - cfg.ALPHA_STALL) / 0.15, 0.0, 1.0)
        C_l = w * np.clip(cfg.LIFT_SLOPE * alpha_eff, -C_l_max, C_l_max)

        # Skip post-stall trig when all active sections are attached
        C_d_post = 0.0
        if np.any(w < 1.0):
            sin_a = np.sin(alpha)
            cos_a = np.cos(alpha)
            C_l = C_l + (1.0 - w) * (2.0 * sin_a * cos_a)
            C_d_post = (1.0 - w) * (2.0 * sin_a * sin_a)

        C_d = (
            (cfg.C_D_0 + cfg.C_D_2 * np.minimum(C_l * C_l, C_l_max_sq))
            * (w_rel * re_scale) ** cfg.RE_EXP
            + C_d_post
        )

        ct = C_l * cos_phi - C_d * sin_phi
        ctau = C_l * sin_phi + C_d * cos_phi

        tip_loss = (2.0 / pi) * np.arccos(
            np.minimum(np.exp(tip_k / np.maximum(sin_phi, 1e-3)), 1.0)
        )
        k = sigma * ct / np.maximum(4.0 * tip_loss * sin_phi * sin_phi, 1e-9)
        a_new = np.where(k >= 2.0 / 3.0, 2.0, k / (1.0 - np.minimum(k, 2.0 / 3.0)))

        k_sw = sigma * ctau / np.maximum(4.0 * tip_loss * sin_phi * cos_phi, 1e-9)
        a_swirl_new = np.where(k_sw <= -1.0 / 3.0, -0.5, k_sw / (1.0 + np.maximum(k_sw, -1.0 / 3.0)))

        a_next = 0.7 * a_act + 0.3 * np.clip(a_new, -0.5, 2.0)
        as_next = 0.7 * as_act + 0.3 * np.clip(a_swirl_new, -0.5, 0.5)

        # Store self-consistent force coefficients and dynamic pressure
        a[active] = a_next
        a_swirl[active] = as_next
        C_T[active] = ct
        C_tau[active] = ctau
        w_rel_sq[active] = w2

        err = np.maximum(
            np.max(np.abs(a_next - a_act), axis=1),
            np.max(np.abs(as_next - as_act), axis=1),
        )
        keep = err >= 1e-5
        if not np.any(keep):
            break
        active = active[keep]
        a_act = a_next[keep]
        as_act = as_next[keep]
        wr_act = wr_act[keep]

    elem = 0.5 * rho * n_blades * chord * dr
    T = np.sum(w_rel_sq * C_T * elem, axis=1)
    tau = np.sum(w_rel_sq * C_tau * (elem * r), axis=1)
    return (float(T[0]), float(tau[0])) if scalar else (T, tau)


_CURVES = {}


def prop_curve(D, P, v, rpm_step=200.0, max_tip_speed=240.0):
    """Cached (RPM, T, Q) arrays capped at a realistic subsonic tip speed."""
    v_key = round(float(v), 6)
    key = (
        D, P, v_key, rho, rpm_step, max_tip_speed,
        cfg.CHORD_SCALE, cfg.ALPHA_0, cfg.C_D_0, cfg.C_D_2,
        cfg.LIFT_SLOPE, cfg.ALPHA_STALL, cfg.RE_REF, cfg.RE_EXP,
    )
    if key not in _CURVES:
        rpm_min = max(500.0, np.floor(50.0 * v_key / (P * inch_to_m) / 100.0) * 100.0)
        tip_rpm = max_tip_speed * 60.0 / (pi * D * inch_to_m)
        rpm_max = min(25000.0, np.ceil(tip_rpm / rpm_step) * rpm_step)
        RPM = np.arange(rpm_min, rpm_max + 1.0, rpm_step)
        _CURVES[key] = (RPM, *propeller(D, P, RPM, v_key))
    return _CURVES[key]


def prop_operating_point(D, P, v, T_input):
    """Monotonic-safe lookup for (rpm, torque) giving T_input at airspeed v."""
    RPM, T, Q = prop_curve(D, P, v)
    i0 = int(np.argmin(T))
    if T_input < T[i0] or T_input > T[-1]:
        return None, None
    idx = i0 + int(np.argmax(T[i0:] >= T_input))
    if idx == i0:
        return float(RPM[i0]), float(Q[i0])
    t0, t1 = T[idx - 1], T[idx]
    frac = (T_input - t0) / (t1 - t0)
    rpm = RPM[idx - 1] + frac * (RPM[idx] - RPM[idx - 1])
    tau = Q[idx - 1] + frac * (Q[idx] - Q[idx - 1])
    return float(rpm), float(tau)


def motor_point(motor, RPM, tau, U_oc=cfg.U_BATT_MIN):
    """DC motor model. Returns (current [A], throttle [-], ESC input power [W])."""
    KV, R, i_0 = motor[:3]
    I = tau * KV * pi / 30 + i_0
    U = RPM / KV + I * R
    THR = U / U_oc
    P = U * I / cfg.ETA_ESC
    return I, THR, P

def pack_current_and_voltage(P_load, U_oc=None, R_batt=None):
    """Vectorized solution to R_batt*I^2 - U_oc*I + P_load = 0."""
    U_oc = cfg.U_BATT_MIN if U_oc is None else U_oc
    R_batt = cfg.R_BATT_OHM if R_batt is None else R_batt
    disc = U_oc * U_oc - 4.0 * R_batt * P_load
    valid = disc >= 0.0
    sqrt_disc = np.sqrt(np.where(valid, disc, 0.0))
    I_b = np.where(valid, (U_oc - sqrt_disc) / (2.0 * R_batt), np.inf)
    U_term = np.where(valid, U_oc - I_b * R_batt, 0.0)
    P_heat = np.where(valid, I_b * I_b * R_batt, np.inf)
    return I_b, U_term, P_heat


def power_breakdown(motor, RPM, torque, n_motors=None, scale=1.0, U_oc=None, r_batt=None):
    """Vectorized motor/battery currents, sagged voltage, throttle, and gross power."""
    n_motors = cfg.N_MOTORS if n_motors is None else n_motors
    U_oc = cfg.U_BATT_MIN if U_oc is None else U_oc
    I_motor, THR_nom, P_esc_in = motor_point(motor, RPM, torque, U_oc=U_oc)
    P_load = n_motors * (P_esc_in * scale) + cfg.P_AVIONICS / cfg.ETA_BEC
    I_batt, U_term, P_heat = pack_current_and_voltage(P_load, U_oc=U_oc, R_batt=r_batt)

    U_motor = THR_nom * U_oc
    safe_u = np.where(U_term > 0.0, U_term, 1.0)
    THR = np.where(U_term > 0.0, U_motor / safe_u, np.inf)
    P_batt = np.where(np.isfinite(I_batt), P_load + P_heat, np.inf)
    return dict(current=I_motor, throttle=THR, u_term=U_term,
                battery_current=I_batt, p_heat=P_heat, power=P_batt)

def full_throttle(D, P, v, motor, U_batt=None, n_motors=None, r_batt=None):
    """At 100% throttle and airspeed v, return (max thrust [N], motor current [A])."""
    U_batt = cfg.U_BATT_MIN if U_batt is None else U_batt
    n_motors = cfg.N_MOTORS if n_motors is None else n_motors
    r_batt = cfg.R_BATT_OHM if r_batt is None else r_batt
    KV, R, i_0 = motor[:3]
    R_eff = R + (n_motors * r_batt / cfg.ETA_ESC)

    RPM, T, Q = prop_curve(D, P, v)
    tau_motor = ((U_batt - RPM / KV) / R_eff - i_0) * 30.0 / (pi * KV)
    excess = tau_motor - Q

    if excess[0] <= 0.0:
        return 0.0, max(0.0, (U_batt - RPM[0] / KV) / R_eff)
    if excess[-1] >= 0.0:
        return np.nan, np.nan

    # First zero-crossing avoids np.interp issues if Q dips near stall
    idx = int(np.argmax(excess <= 0.0))
    e0, e1 = excess[idx - 1], excess[idx]
    frac = e0 / (e0 - e1)
    n = RPM[idx - 1] + frac * (RPM[idx] - RPM[idx - 1])
    T_interp = T[idx - 1] + frac * (T[idx] - T[idx - 1])
    I = (U_batt - n / KV) / R_eff
    return float(T_interp), float(I)


def _phase_point(D, P, phase, v, af, n_motors, v_wind, v_stall):
    """Single airspeed operating point for a phase, or None if stall/ground/thrust limits fail."""
    if phase.get("max_v_air") is not None and v > phase["max_v_air"] + 1e-9:
        return None

    turn_radius = phase.get("turn_radius")
    n_load = load_factor(v, turn_radius)

    if v < 1.15 * v_stall * np.sqrt(n_load):
        return None
    if phase["name"] == "loiter" and v < 1.25 * abs(v_wind):
        return None

    if "distance" in phase:
        v_ground = v + v_wind if phase["leg"] == "out" else v - v_wind
        if v_ground < phase.get("min_ground", 0.5) - 1e-9:
            return None
        duration = phase["distance"] / v_ground
    else:
        duration = phase["duration"]

    thrust = required_thrust(v, phase.get("climb", 0), turn_radius, n_motors=n_motors, airframe=af) / n_motors
    RPM, torque = prop_operating_point(D, P, v, thrust)
    if RPM is None:
        return None
    eta_prop = thrust * v / (torque * RPM * pi / 30)
    return dict(V=v, duration=duration, thrust=thrust, rpm=RPM, torque=torque, eta=eta_prop, v_wind=v_wind)


def evaluate_prop(D, P, m=None, n_motors=None, v_wind=None,
                  phases=None, reverse_wind=None, v_wind_home=None, airframe=None):
    """Per-phase operating points (vectorized candidates) with native asymmetric wind."""
    af = _get_airframe(airframe, m)
    n_motors = cfg.N_MOTORS if n_motors is None else n_motors
    v_wind = cfg.V_WIND if v_wind is None else v_wind
    phases = cfg.PHASES if phases is None else phases
    reverse_wind = cfg.WIND_REVERSES_ON_RETURN if reverse_wind is None else reverse_wind

    v_stall = np.sqrt(af.m * g / (0.5 * rho * af.a_wing * af.c_l_max))
    v_min = np.ceil(max(v_stall * 1.15, 1.0) / cfg.V_OPT_STEP) * cfg.V_OPT_STEP
    v_grid = np.arange(v_min, cfg.V_OPT_MAX + 1e-9, cfg.V_OPT_STEP)

    points = {}
    for phase in phases:
        if phase.get("leg") == "home":
            w = v_wind_home if v_wind_home is not None else (-v_wind if reverse_wind else v_wind)
        else:
            w = v_wind

        if phase.get("V") is not None:
            pt = _phase_point(D, P, phase, phase["V"], af, n_motors, w, v_stall)
            if pt is None:
                return None
            points[phase["name"]] = pt
        else:
            cands = [
                pt for V in v_grid
                if (pt := _phase_point(D, P, phase, float(V), af, n_motors, w, v_stall)) is not None
            ]
            if not cands:
                return None
            keys = ("V", "duration", "thrust", "rpm", "torque", "eta")
            points[phase["name"]] = {
                "candidates": {k: np.array([c[k] for c in cands], dtype=float) for k in keys},
                "v_wind": w,
            }
    return points


def evaluate(D, P, motor_name, points, m=None, n_motors=None, airframe=None, r_batt=None):
    """Mission energy, feasibility, and per-phase breakdown for one prop + motor."""
    af = _get_airframe(airframe, m)
    n_motors = cfg.N_MOTORS if n_motors is None else n_motors
    motor = cfg.MOTORS[motor_name]
    motor_burst_lim = min(motor[3], cfg.I_MAX_ESC)
    motor_cont_lim = min(cfg.I_CONT_FRACTION * motor[3], cfg.I_MAX_ESC)
    I_batt_cont_lim = cfg.I_CELL_CONTINUOUS * cfg.CELLS_PARALLEL
    I_batt_pulse_lim = cfg.I_CELL_PULSE * cfg.CELLS_PARALLEL
    P_avionics_batt = cfg.P_AVIONICS / cfg.ETA_BEC
    wind_oh = cfg.LOITER_WIND_OVERHEAD
    E, failures, phases = 0.0, [], {}

    if motor[4] is not None and cfg.CELLS_SERIES > motor[4]:
        failures.append("max S cells")

    for name, p in points.items():
        is_launch = (name == cfg.LAUNCH_PHASE)
        THR_limit = cfg.THR_MAX_CLIMB if is_launch else cfg.THR_MAX_CRUISE
        I_limit = motor_burst_lim if is_launch else motor_cont_lim
        I_batt_limit = I_batt_pulse_lim if is_launch else I_batt_cont_lim

        # Fixes KeyError: 0 (v_wind lives on p directly for both fixed and candidate phases)
        v_wind_abs = abs(p.get("v_wind", cfg.V_WIND))
        loiter_factor = 1 + wind_oh * min(v_wind_abs / 15, 1.5) if name == "loiter" else 1
        U_oc = cfg.U_BATT_SPRINT if name == "sprint" else cfg.U_BATT_MIN

        if "candidates" in p:
            c = p["candidates"]
            pb = power_breakdown(motor, c["rpm"], c["torque"], n_motors=n_motors, scale=loiter_factor, U_oc=U_oc, r_batt=r_batt)
            e = pb["power"] * c["duration"] / 3600.0
            ok = (
                np.isfinite(pb["battery_current"])
                & (pb["throttle"] <= THR_limit)
                & (pb["current"] <= I_limit)
                & (pb["battery_current"] <= I_batt_limit)
            )
            idx = int(np.argmin(np.where(ok, e, np.inf))) if np.any(ok) else int(np.argmin(e))
            chosen = {
                **{k: float(v[idx]) for k, v in c.items()},
                **{k: float(v[idx]) for k, v in pb.items()},
                "v_wind": p["v_wind"],
                "energy": float(e[idx]),
            }
        else:
            pb = power_breakdown(motor, p["rpm"], p["torque"], n_motors=n_motors, scale=loiter_factor, U_oc=U_oc, r_batt=r_batt)
            chosen = {
                **p,
                **{k: float(v) for k, v in pb.items()},
                "energy": float(pb["power"] * p["duration"] / 3600.0),
            }

        if not np.isfinite(chosen["battery_current"]):
            failures.append(f"{name} voltage collapse")
        else:
            if chosen["throttle"] > THR_limit:
                failures.append(f"{name} throttle")
            if chosen["battery_current"] > I_batt_limit:
                failures.append(f"{name} battery current")
        if chosen["current"] > I_limit:
            failures.append(f"{name} {'burst' if is_launch else 'thermal'} current")

        E += chosen["energy"]
        phases[name] = chosen

    if not np.isfinite(E) or E > cfg.E_PACK * cfg.USABLE_BATT:
        failures.append("usable battery energy")

    v_stall = np.sqrt(af.m * g / (0.5 * rho * af.a_wing * af.c_l_max))
    v_climb = points[cfg.LAUNCH_PHASE]["V"]
    v_exit = cfg.V_LAUNCH_EXIT or (1.1 * v_stall)
    if v_exit < 1.15 * v_stall:
        failures.append("rail exit stall margin")

    T_climb = points[cfg.LAUNCH_PHASE]["thrust"]
    T_target = cfg.T_LAUNCH_MARGIN * T_climb

    def check_thrust_point(v, label):
        T_max, I_max = full_throttle(D, P, v, motor, n_motors=n_motors, r_batt=r_batt)
        if not np.isfinite(T_max):
            failures.append(f"{label} rpm cap")
            return T_max, I_max, np.inf
        if T_max >= T_target:
            RPM_req, q_req = prop_operating_point(D, P, v, T_target)
            if RPM_req is None:
                failures.append(f"{label} thrust")
                return T_max, I_max, np.inf
            pb = power_breakdown(motor, RPM_req, q_req, n_motors=n_motors, r_batt=r_batt)
            I_mot, I_bat = float(pb["current"]), float(pb["battery_current"])
        else:
            failures.append(f"{label} thrust")
            I_mot = I_max
            I_bat = (n_motors * I_max / cfg.ETA_ESC + P_avionics_batt / cfg.U_BATT_MIN
                     if np.isfinite(I_max) else np.inf)
        if np.isfinite(I_mot) and I_mot > motor_burst_lim:
            failures.append(f"{label} motor current")
        if I_bat > I_batt_pulse_lim:
            failures.append(f"{label} battery current")
        return T_max, I_mot, I_bat

    T_max, I_launch, I_batt_launch = check_thrust_point(v_climb, "launch")
    check_thrust_point(v_exit, "rail exit")

    oei_margin = None
    if n_motors > 1 and cfg.REQUIRE_ONE_MOTOR_OUT:
        T_one, I_one = full_throttle(D, P, af.oei_speed, motor, n_motors=1, r_batt=r_batt)
        if not np.isfinite(T_one):
            oei_margin = np.nan
            failures.append("one motor out rpm cap")
        else:
            oei_margin = T_one / (af.oei_drag_factor * drag(af.oei_speed, None, n_motors=n_motors, airframe=af))
            if oei_margin < 1:
                failures.append("one motor out thrust")
        if np.isfinite(I_one) and I_one > motor_burst_lim:
            failures.append("one motor out current")

    margin = (T_max / T_climb) if np.isfinite(T_max) else np.nan
    return dict(prop=f"{D}x{P}", motor=motor_name, energy=E, ok=not failures, failures=failures,
                margin=margin, t_max=T_max, i_full=I_launch, i_batt=I_batt_launch,
                oei=oei_margin, phases=phases)


def run_sizing(m=None, n_motors=None, v_wind=None, phases=None, airframe=None):
    """Evaluate all prop + motor combinations and rank feasible designs by mission energy."""
    af = _get_airframe(airframe, m)
    n_motors = cfg.N_MOTORS if n_motors is None else n_motors
    v_wind = cfg.V_WIND if v_wind is None else v_wind
    phases = cfg.PHASES if phases is None else phases

    results, unreachable = [], []
    for D, P in itertools.product(cfg.DIAMETERS, cfg.PITCHES):
        points = evaluate_prop(D, P, n_motors=n_motors, v_wind=v_wind, phases=phases, airframe=af)
        if points is None:
            unreachable.append(f"{D}x{P}")
            continue
        for motor_name in cfg.MOTORS:
            results.append(evaluate(D, P, motor_name, points, n_motors=n_motors, airframe=af))

    results.sort(key=lambda r: (
        not r["ok"],
        round(r["energy"], 1) if np.isfinite(r["energy"]) else float("inf"),
    ))
    feasible = [r for r in results if r["ok"]]
    E_min = feasible[0] if feasible else None
    recommended = None
    if feasible:
        close = [r for r in feasible if r["energy"] <= (1 + cfg.E_TOLERANCE) * E_min["energy"]]
        recommended = max(close, key=lambda r: r["margin"])
    return results, feasible, E_min, recommended, unreachable


def resolve_target_config(m=None, n_motors=None, v_wind=None, phases=None, results_tuple=None, airframe=None):
    """Return cfg.SHOW_CONFIG (only for matching n_motors) or the top recommended config."""
    n_eff = cfg.N_MOTORS if n_motors is None else n_motors
    if cfg.SHOW_CONFIG is not None and n_eff == cfg.N_MOTORS:
        return cfg.SHOW_CONFIG
    if results_tuple is None:
        results_tuple = run_sizing(m=m, n_motors=n_eff, v_wind=v_wind, phases=phases, airframe=airframe)
    results, _, _, rec, _ = results_tuple
    pick = rec or (results[0] if results else None)
    if pick is None:
        return None
    D_str, P_str = pick["prop"].split("x")
    return (float(D_str), float(P_str), pick["motor"])


def explain(D, P, motor_name, title, phases=None, airframe=None):
    """Print phase-by-phase breakdown for one prop + motor configuration."""
    af = _get_airframe(airframe)
    phases = cfg.PHASES if phases is None else phases
    
    if motor_name not in cfg.MOTORS:
        print(f"\nMotor '{motor_name}' is not in MOTORS.")
        return
    points = evaluate_prop(D, P, phases=phases, airframe=af)
    if points is None:
        print(f"\n{D:g}x{P:g} cannot reach required thrust/speed in all phases.")
        return

    r = evaluate(D, P, motor_name, points, airframe=af)
    names = [p["name"] for p in phases]
    ph = [r["phases"][n] for n in names]
    usable = cfg.E_PACK * cfg.USABLE_BATT
    v_stall = np.sqrt(af.m * g / (0.5 * rho * af.a_wing * af.c_l_max))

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
        ("Terminal voltage [V]",    [p["u_term"] for p in ph], ".1f")
    ]
    for label, vals, fmt in rows:
        print(f"{label:<30}" + "".join(f"{v:>10{fmt}}" for v in vals))

    verdict = "FITS" if r["energy"] <= usable else "EXCEEDS BATTERY"
    print(f"\nTotal energy: {r['energy']:.0f} / {usable:.0f} Wh usable ({verdict})")
    if r["oei"] is not None:
        print(f"One-motor-out margin at {af.oei_speed:.0f} m/s: {r['oei']:.2f}x")
    print("Limits:", ", ".join(r["failures"]) if r["failures"] else "All OK")


def main():
    usable = cfg.E_PACK * cfg.USABLE_BATT
    wind_mode = "reversing" if cfg.WIND_REVERSES_ON_RETURN else "constant"
    print(f"{cfg.N_MOTORS} motor(s) | {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P: "
          f"{cfg.E_PACK:.0f} Wh ({usable:.0f} Wh usable), {cfg.U_BATT_MIN:.1f} V loaded | "
          f"Wind: {cfg.V_WIND} m/s ({wind_mode})")
    
    sizing_out = run_sizing()
    results, _, min_energy, recommended, unreachable = sizing_out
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
        print("Unreachable thrust/speed:", ", ".join(unreachable))

    target = resolve_target_config(results_tuple=sizing_out)
    if target:
        explain(*target, "CHOSEN CONFIGURATION" if cfg.SHOW_CONFIG else "RECOMMENDED CONFIGURATION")


if __name__ == "__main__":
    main()