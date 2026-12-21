#%%
"""Propeller and motor sizing for a fixed-wing SSRS rescue drone."""
import itertools
import numpy as np
import parameters_v7 as cfg

pi = np.pi
inch_to_m = 0.0254
mu_air = 1.81e-5
g = 9.81
rho = 1.225


def drag_area(v):
    """Scale OpenVSP reference D/q [m^2] with Re^-0.2 (matches Schlichting within 0.2%)."""
    return cfg.D_OVER_Q * (v / cfg.V_REF_OPENVSP) ** -0.2


def load_factor(v, turn_radius=None):
    """Compute aerodynamic load factor n = 1/cos(bank) for a turn."""
    return np.hypot(1, v**2 / (g * turn_radius)) if turn_radius else 1


def drag(v, turn_radius=None, m=cfg.M, n_motors=cfg.N_MOTORS):
    """Compute total airframe drag [N] (parasitic + bank-adjusted induced drag)."""
    q = 0.5 * rho * v**2
    n_load = load_factor(v, turn_radius)
    F_parasitic = q * (drag_area(v) + cfg.EXTRA_CDA_PER_MOTOR * (n_motors - 1))
    F_induced = (n_load * m * g)**2 / (q * pi * cfg.SPAN**2 * cfg.E_OSWALD)
    return F_parasitic + F_induced


def required_thrust(v, climb_deg=0, turn_radius=None, m=cfg.M, n_motors=cfg.N_MOTORS):
    """Compute total aircraft thrust required for climb, turn, or level flight."""
    return drag(v, turn_radius, m, n_motors) + m * g * np.sin(np.radians(climb_deg))


def propeller(D, P, RPM, v, n_blades=2, n_sections=30):
    """Solve Blade Element Momentum equations for thrust and torque."""
    scalar = np.ndim(RPM) == 0
    RPM = np.atleast_1d(np.asarray(RPM, dtype=float))[:, None]
    R = D * inch_to_m / 2
    omega = RPM * pi / 30

    # Discretize blade radius and define chord/pitch distribution
    r = np.linspace(0.15 * R, 0.99 * R, n_sections)
    dr = r[1] - r[0]
    chord = cfg.CHORD_SCALE * R * (0.22 - 0.1 * r / R)
    blade_angle = np.arctan(P * inch_to_m / (2 * pi * r))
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
        C_d = (cfg.C_D_0 + cfg.C_D_2 * np.minimum(C_l**2, C_l_max**2)) * (Re / cfg.RE_REF)**cfg.RE_EXP \
             + (1 - w) * 2 * np.sin(alpha)**2

        # Project section lift/drag into thrust and torque directions
        C_T = C_l * np.cos(phi) - C_d * np.sin(phi)
        C_tau = C_l * np.sin(phi) + C_d * np.cos(phi)

        # Apply Prandtl tip-loss correction and under-relaxed momentum update
        tip_loss = 2 / pi * np.arccos(np.exp(-n_blades * (R - r) / (2 * r * np.maximum(np.sin(phi), 1e-3))))
        # a_new = sigma * C_T / (4 * tip_loss * np.sin(phi)**2 - sigma * C_T + 1e-9)
        # a_swirl_new = sigma * C_tau / (4 * tip_loss * np.sin(phi) * np.cos(phi) + sigma * C_tau)
        k = sigma * C_T / np.maximum(4 * tip_loss * np.sin(phi)**2, 1e-9)
        a_new = np.where(k >= 2 / 3, 2.0, k / (1 - k))
        k_sw = sigma * C_tau / np.maximum(4 * tip_loss * np.sin(phi) * np.cos(phi), 1e-9)
        a_swirl_new = np.where(k_sw <= -1 / 3, -0.5, k_sw / (1 + k_sw))
        a_next = 0.7 * a + 0.3 * np.clip(a_new, -0.5, 2)
        a_swirl = 0.7 * a_swirl + 0.3 * np.clip(a_swirl_new, -0.5, 0.5)

        if np.max(np.abs(a_next - a)) < 1e-5:
            a = a_next
            break
        a = a_next

    # Integrate elemental thrust and torque across blade span
    w_rel_sq = (v * (1 + a))**2 + (omega * r * (1 - a_swirl))**2
    T = np.sum(0.5 * rho * w_rel_sq * n_blades * chord * C_T, axis=1) * dr
    tau = np.sum(0.5 * rho * w_rel_sq * n_blades * chord * C_tau * r, axis=1) * dr
    return (T[0], tau[0]) if scalar else (T, tau)


_CURVES = {}


def prop_curve(D, P, v):
    """Cached arrays at airspeed V."""
    key = (D, P, v, rho, cfg.CHORD_SCALE, cfg.ALPHA_0, cfg.C_D_0, cfg.C_D_2)
    if key not in _CURVES:
        RPM_min = max(500, np.floor(50 * v / (P * inch_to_m) / 100) * 100)
        RPM = np.arange(RPM_min, 25001, 100)
        _CURVES[key] = (RPM, *propeller(D, P, RPM, v))
    return _CURVES[key]


def prop_operating_point(D, P, v, T_input):
    """Return (rpm, torque) giving T_input at airspeed v, or (None, None) if unreachable."""
    RPM, T, Q = prop_curve(D, P, v)
    if T_input < T[0] or T_input > T[-1]:
        return None, None
    RPM_interp = np.interp(T_input, T, RPM)
    tau_interp = np.interp(RPM_interp, RPM, Q)
    return RPM_interp, tau_interp


# def motor_point(motor, RPM, tau):
#     """DC motor model. Returns (current [A], throttle [-], battery power [W])."""
#     KV, R, i_0 = motor[:3]
#     I = tau * KV * pi / 30 + i_0
#     U = RPM / KV + I * R
#     THR = U / cfg.U_BATT_MIN
#     P = U * I / cfg.ETA_ESC
#     return I, THR, P

# def power_breakdown(motor, RPM, torque, n_motors=cfg.N_MOTORS, scale=1.0):
#     """Compute motor/battery currents, sagged voltage, throttle, and gross battery power."""
#     I_motor, THR_nom, P_esc_in = motor_point(motor, RPM, torque)
#     P_load = n_motors * (P_esc_in * scale) + cfg.P_AVIONICS / cfg.ETA_BEC
#     I_batt, U_term, P_heat = pack_current_and_voltage(P_load)

#     U_motor = THR_nom * cfg.U_BATT_MIN
#     THR = U_motor / U_term if U_term > 0 else np.inf
#     P_batt = (P_load + P_heat) if np.isfinite(I_batt) else np.inf
#     return dict(current=I_motor, throttle=THR, u_term=U_term,
#                 battery_current=I_batt, p_heat=P_heat, power=P_batt)

def motor_point(motor, RPM, tau, U_oc=cfg.U_BATT_MIN):
    """DC motor model. Returns (current [A], throttle [-], ESC input power [W])."""
    KV, R, i_0 = motor[:3]
    I = tau * KV * pi / 30 + i_0
    U = RPM / KV + I * R
    THR = U / U_oc
    P = U * I / cfg.ETA_ESC
    return I, THR, P

def pack_current_and_voltage(P_load, U_oc=cfg.U_BATT_MIN, R_batt=cfg.R_BATT_OHM):
    """Solve R_batt*I^2 - U_oc*I + P_load = 0. Returns (I_batt [A], U_term [V], P_heat [W])."""
    disc = U_oc**2 - 4 * R_batt * P_load
    if disc < 0:
        return np.inf, 0, np.inf   # Exceeds max power transfer (voltage collapse)

    I_b = (U_oc - np.sqrt(disc)) / (2 * R_batt)
    U_term = U_oc - I_b * R_batt
    return I_b, U_term, I_b**2 * R_batt

def power_breakdown(motor, RPM, torque, n_motors=cfg.N_MOTORS, scale=1.0, U_oc=cfg.U_BATT_MIN):
    """Compute motor/battery currents, sagged voltage, throttle, and gross battery power."""
    I_motor, THR_nom, P_esc_in = motor_point(motor, RPM, torque, U_oc=U_oc)
    P_load = n_motors * (P_esc_in * scale) + cfg.P_AVIONICS / cfg.ETA_BEC
    I_batt, U_term, P_heat = pack_current_and_voltage(P_load, U_oc=U_oc)

    U_motor = THR_nom * U_oc
    THR = U_motor / U_term if U_term > 0 else np.inf
    P_batt = (P_load + P_heat) if np.isfinite(I_batt) else np.inf
    return dict(current=I_motor, throttle=THR, u_term=U_term,
                battery_current=I_batt, p_heat=P_heat, power=P_batt)

def full_throttle(D, P, v, motor, U_batt=cfg.U_BATT_MIN, n_motors=cfg.N_MOTORS):
    """At 100% throttle and airspeed v, return (max thrust [N], motor current [A])."""
    KV, R, i_0 = motor[:3]
    R_batt = cfg.R_BATT_OHM
    R_eff = R + (n_motors * R_batt / cfg.ETA_ESC)

    RPM, T, Q = prop_curve(D, P, v)
    tau_motor = ((U_batt - RPM / KV) / R_eff - i_0) * 30 / (pi * KV)
    excess = tau_motor - Q

    # Guard against np.interp silently clamping outside [RPM_min, 25000]
    if excess[0] <= 0:
        # Motor cannot overcome prop torque even at RPM_min (undersized motor / oversized prop)
        I_stall = max(0, (U_batt - RPM[0] / KV) / R_eff)
        return 0, I_stall
    if excess[-1] >= 0:
        # Equilibrium RPM exceeds prop_curve upper limit (25,000 rpm)
        return np.nan, np.nan

    n = np.interp(0, -excess, RPM)
    T_interp = np.interp(n, RPM, T)
    I = (U_batt - n / KV) / R_eff
    return T_interp, I


def _phase_point(D, P, phase, v, m, n_motors, v_wind, v_stall):
    """Single airspeed operating point for a phase, or None if stall/ground/thrust limits fail."""
    turn_radius = phase.get("turn_radius")
    n_load = load_factor(v, turn_radius)

    # Enforce stall margin (scaled by sqrt(n) in turns) and station-keeping in loiter wind
    if v < 1.15 * v_stall * np.sqrt(n_load):
        return None
    if phase["name"] == "loiter" and v < 1.25 * abs(v_wind):
        return None

    if "distance" in phase:
        v_ground = v + v_wind if phase["leg"] == "out" else v - v_wind
        if v_ground < phase.get("min_ground", 0.5):
            return None
        duration = phase["distance"] / v_ground
    else:
        duration = phase["duration"]

    thrust = required_thrust(v, phase.get("climb", 0), turn_radius, m, n_motors) / n_motors
    RPM, torque = prop_operating_point(D, P, v, thrust)
    if RPM is None:
        return None
    eta_prop = thrust * v / (torque * RPM * pi / 30)
    return dict(V=v, duration=duration, thrust=thrust, rpm=RPM, torque=torque, eta=eta_prop, v_wind=v_wind)


# def evaluate_prop(D, P, m=cfg.M, n_motors=cfg.N_MOTORS, v_wind=cfg.V_WIND, phases=cfg.PHASES):
#     """Per-phase operating points of one prop. Returns None if any phase is unreachable."""
#     v_stall = np.sqrt(m * g / (0.5 * rho * cfg.A_WING * cfg.C_L_MAX))
#     points = {}
#     for phase in phases:
#         if phase.get("V") is not None:
#             pt = _phase_point(D, P, phase, phase["V"], m, n_motors, v_wind, v_stall)
#             if pt is None:
#                 return None
#             points[phase["name"]] = pt
#         else:
#             v_min = np.ceil(max(v_stall * 1.15, 1) / cfg.V_OPT_STEP) * cfg.V_OPT_STEP
#             candidates = [
#                 pt for V in np.arange(v_min, cfg.V_OPT_MAX + 1e-9, cfg.V_OPT_STEP)
#                 if (pt := _phase_point(D, P, phase, float(V), m, n_motors, v_wind, v_stall)) is not None
#             ]
#             if not candidates:
#                 return None
#             points[phase["name"]] = dict(candidates=candidates)
#     return points


def evaluate_prop(D, P, m=cfg.M, n_motors=cfg.N_MOTORS, v_wind=cfg.V_WIND,
                  phases=cfg.PHASES, reverse_wind=None):
    """Per-phase operating points of one prop. Returns None if any phase is unreachable."""
    if reverse_wind is None:
        reverse_wind = cfg.WIND_REVERSES_ON_RETURN
    v_stall = np.sqrt(m * g / (0.5 * rho * cfg.A_WING * cfg.C_L_MAX))
    points = {}
    for phase in phases:
        w = -v_wind if (reverse_wind and phase.get("leg") == "home") else v_wind
        if phase.get("V") is not None:
            pt = _phase_point(D, P, phase, phase["V"], m, n_motors, w, v_stall)
            if pt is None:
                return None
            points[phase["name"]] = pt
        else:
            v_min = np.ceil(max(v_stall * 1.15, 1) / cfg.V_OPT_STEP) * cfg.V_OPT_STEP
            candidates = [
                pt for V in np.arange(v_min, cfg.V_OPT_MAX + 1e-9, cfg.V_OPT_STEP)
                if (pt := _phase_point(D, P, phase, float(V), m, n_motors, w, v_stall)) is not None
            ]
            if not candidates:
                return None
            points[phase["name"]] = dict(candidates=candidates)
    return points


def evaluate(D, P, motor_name, points, m=cfg.M, n_motors=cfg.N_MOTORS):
    """Mission energy, feasibility, and per-phase breakdown for one prop + motor."""
    motor = cfg.MOTORS[motor_name]
    motor_burst_lim = min(motor[3], cfg.I_MAX_ESC)
    motor_cont_lim = min(cfg.I_CONT_FRACTION * motor[3], cfg.I_MAX_ESC)
    I_batt_cont_lim = cfg.I_CELL_CONTINUOUS * cfg.CELLS_PARALLEL
    I_batt_pulse_lim = cfg.I_CELL_PULSE * cfg.CELLS_PARALLEL
    P_avionics_batt = cfg.P_AVIONICS /cfg.ETA_BEC
    wind_oh = cfg.LOITER_WIND_OVERHEAD
    E, failures, phases = 0, [], {}

    # Check motor voltage rating against battery series cell count
    if motor[4] is not None and cfg.CELLS_SERIES > motor[4]:
        failures.append("max S cells")

    # def eval_point(p, THR_lim, I_lim, I_batt_lim, loiter_factor=1):
    #     pb = power_breakdown(motor, p["rpm"], p["torque"], n_motors=n_motors, scale=loiter_factor)
    #     e = pb["power"] * p["duration"] / 3600
    #     ok = (np.isfinite(pb["battery_current"]) 
    #           and pb["throttle"] <= THR_lim
    #           and pb["current"] <= I_lim 
    #           and pb["battery_current"] <= I_batt_lim)
    #     return ok, {**p, **pb, "energy": e}

    # # Sum per-phase energy and verify thermal / throttle / continuous-vs-pulse battery limits
    # for name, p in points.items():
    #     is_launch = (name == cfg.LAUNCH_PHASE)
    #     THR_limit = cfg.THR_MAX_CLIMB if is_launch else cfg.THR_MAX_CRUISE
    #     I_limit = motor_burst_lim if is_launch else motor_cont_lim
    #     I_batt_limit = I_batt_pulse_lim if is_launch else I_batt_cont_lim

    #     sample = p["candidates"][0] if "candidates" in p else p
    #     v_wind_abs = abs(sample.get("v_wind", cfg.V_WIND))
    #     loiter_factor = 1 + wind_oh * min(v_wind_abs / 15, 1.5) if name == "loiter" else 1

    #     if "candidates" in p:
    #         evaluated = [eval_point(c, THR_limit, I_limit, I_batt_limit, loiter_factor) for c in p["candidates"]]
    #         valid = [ep for ok, ep in evaluated if ok]
    #         chosen = min(valid or [ep for _, ep in evaluated], key=lambda ep: ep["energy"])
    #     else:
    #         _, chosen = eval_point(p, THR_limit, I_limit, I_batt_limit, loiter_factor)
    
    def eval_point(p, THR_lim, I_lim, I_batt_lim, loiter_factor=1, U_oc=cfg.U_BATT_MIN):
        pb = power_breakdown(motor, p["rpm"], p["torque"], n_motors=n_motors,
                             scale=loiter_factor, U_oc=U_oc)
        e = pb["power"] * p["duration"] / 3600
        ok = (np.isfinite(pb["battery_current"])
              and pb["throttle"] <= THR_lim
              and pb["current"] <= I_lim
              and pb["battery_current"] <= I_batt_lim)
        return ok, {**p, **pb, "energy": e}

    for name, p in points.items():
        is_launch = (name == cfg.LAUNCH_PHASE)
        THR_limit = cfg.THR_MAX_CLIMB if is_launch else cfg.THR_MAX_CRUISE
        I_limit = motor_burst_lim if is_launch else motor_cont_lim
        I_batt_limit = I_batt_pulse_lim if is_launch else I_batt_cont_lim

        sample = p["candidates"][0] if "candidates" in p else p
        v_wind_abs = abs(sample.get("v_wind", cfg.V_WIND))
        loiter_factor = 1 + wind_oh * min(v_wind_abs / 15, 1.5) if name == "loiter" else 1
        U_oc = cfg.U_BATT_SPRINT if name == "sprint" else cfg.U_BATT_MIN

        if "candidates" in p:
            evaluated = [eval_point(c, THR_limit, I_limit, I_batt_limit, loiter_factor, U_oc=U_oc)
                         for c in p["candidates"]]
            valid = [ep for ok, ep in evaluated if ok]
            chosen = min(valid or [ep for _, ep in evaluated], key=lambda ep: ep["energy"])
        else:
            _, chosen = eval_point(p, THR_limit, I_limit, I_batt_limit, loiter_factor, U_oc=U_oc)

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

    # Verify total mission energy fits within usable battery capacity
    if not np.isfinite(E) or E > cfg.E_PACK * cfg.USABLE_BATT:
        failures.append("usable battery energy")
    
    # Verify launch thrust margin at climb speed and rail-launch exit speed
    v_stall = np.sqrt(m * g / (0.5 * rho * cfg.A_WING * cfg.C_L_MAX))
    v_climb = points[cfg.LAUNCH_PHASE]["V"]
    v_exit = cfg.V_LAUNCH_EXIT or (1.1 * v_stall)
    
    if v_exit < 1.15 * v_stall:
        failures.append("rail exit stall margin")
    
    T_climb = points[cfg.LAUNCH_PHASE]["thrust"]
    T_target = cfg.T_LAUNCH_MARGIN * T_climb

    def check_thrust_point(v, label):
        T_max, I_max = full_throttle(D, P, v, motor, n_motors=n_motors)
        if not np.isfinite(T_max):
            failures.append(f"{label} rpm cap")
            return T_max, I_max, np.inf

        if T_max >= T_target:
            RPM_req, q_req = prop_operating_point(D, P, v, T_target)
            if RPM_req is None:
                failures.append(f"{label} thrust")
                return T_max, I_max, np.inf
            pb = power_breakdown(motor, RPM_req, q_req, n_motors=n_motors)
            I_mot, I_bat = pb["current"], pb["battery_current"]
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

    # Verify One-Engine-Inoperative (OEI) safety if multi-motor
    oei_margin = None
    if n_motors > 1 and cfg.REQUIRE_ONE_MOTOR_OUT:
        T_one, I_one = full_throttle(D, P, cfg.OEI_SPEED, motor, n_motors=1)
        if not np.isfinite(T_one):
            oei_margin = np.nan
            failures.append("one motor out rpm cap")
        else:
            oei_margin = T_one / (cfg.OEI_DRAG_FACTOR * drag(cfg.OEI_SPEED, None, m, n_motors))
            if oei_margin < 1:
                failures.append("one motor out thrust")
        if np.isfinite(I_one) and I_one > motor_burst_lim:
            failures.append("one motor out current")

    margin = (T_max / T_climb) if np.isfinite(T_max) else np.nan
    return dict(prop=f"{D}x{P}", motor=motor_name, energy=E, ok=not failures, failures=failures,
                margin=margin, t_max=T_max, i_full=I_launch, i_batt=I_batt_launch,
                oei=oei_margin, phases=phases)


def run_sizing(m=cfg.M, n_motors=cfg.N_MOTORS, v_wind=cfg.V_WIND, phases=cfg.PHASES):
    """Evaluate all prop + motor combinations and rank feasible designs by mission energy."""
    results, unreachable = [], []
    for D, P in itertools.product(cfg.DIAMETERS, cfg.PITCHES):
        points = evaluate_prop(D, P, m, n_motors, v_wind, phases)
        if points is None:
            unreachable.append(f"{D}x{P}")
            continue
        for motor_name in cfg.MOTORS:
            results.append(evaluate(D, P, motor_name, points, m, n_motors))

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


def resolve_target_config(m=cfg.M, n_motors=cfg.N_MOTORS, v_wind=cfg.V_WIND, phases=cfg.PHASES):
    """Return cfg.SHOW_CONFIG if set, otherwise the top recommended (D, P, motor_name)."""
    if cfg.SHOW_CONFIG is not None:
        return cfg.SHOW_CONFIG
    results, _, _, rec, _ = run_sizing(m=m, n_motors=n_motors, v_wind=v_wind, phases=phases)
    pick = rec or (results[0] if results else None)
    if pick is None:
        return None
    D_str, P_str = pick["prop"].split("x")
    return (float(D_str), float(P_str), pick["motor"])


def explain(D, P, motor_name, title, phases=cfg.PHASES):
    """Print phase-by-phase breakdown for one prop + motor configuration."""
    if motor_name not in cfg.MOTORS:
        print(f"\nMotor '{motor_name}' is not in MOTORS.")
        return
    points = evaluate_prop(D, P, phases=phases)
    if points is None:
        print(f"\n{D:g}x{P:g} cannot reach required thrust/speed in all phases.")
        return

    r = evaluate(D, P, motor_name, points)
    names = [p["name"] for p in phases]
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
        ("Terminal voltage [V]",    [p["u_term"] for p in ph], ".1f")
    ]
    for label, vals, fmt in rows:
        print(f"{label:<30}" + "".join(f"{v:>10{fmt}}" for v in vals))

    verdict = "FITS" if r["energy"] <= usable else "EXCEEDS BATTERY"
    print(f"\nTotal energy: {r['energy']:.0f} / {usable:.0f} Wh usable ({verdict})")
    if r["oei"] is not None:
        print(f"One-motor-out margin at {cfg.OEI_SPEED:.0f} m/s: {r['oei']:.2f}x")
    print("Limits:", ", ".join(r["failures"]) if r["failures"] else "All OK")


def main():
    usable = cfg.E_PACK * cfg.USABLE_BATT
    print(f"{cfg.N_MOTORS} motor(s) | {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P: "
          f"{cfg.E_PACK:.0f} Wh ({usable:.0f} Wh usable), {cfg.U_BATT_MIN:.1f} V loaded | Wind: {cfg.V_WIND} m/s")

    wind_mode = "reversing" if cfg.WIND_REVERSES_ON_RETURN else "constant"
    print(f"{cfg.N_MOTORS} motor(s) | {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P: "
          f"{cfg.E_PACK:.0f} Wh ({usable:.0f} Wh usable), {cfg.U_BATT_MIN:.1f} V loaded | "
          f"Wind: {cfg.V_WIND} m/s ({wind_mode})")
    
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
        print("Unreachable thrust/speed:", ", ".join(unreachable))

    target = resolve_target_config()
    if target:
        explain(*target, "CHOSEN CONFIGURATION" if cfg.SHOW_CONFIG else "RECOMMENDED CONFIGURATION")


if __name__ == "__main__":
    main()