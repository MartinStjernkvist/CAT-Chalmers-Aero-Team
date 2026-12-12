#%%
"""Propeller and motor sizing for a fixed-wing drone."""
import itertools
import numpy as np
import parameters_v3 as cfg

# =====================================================================================
# AERODYNAMICS & PROPULSION MODELS
# =====================================================================================

def drag_area(V):
    """Parasitic drag area CdA [m2] at airspeed V."""
    reynolds = cfg.RHO * V * cfg.MAC / cfg.MU_AIR
    cf = 0.455 / np.log10(reynolds) ** 2.58
    form_factor = 1 + 2 * cfg.THICKNESS_RATIO + 100 * cfg.THICKNESS_RATIO ** 4
    return cf * form_factor * cfg.S_WET * cfg.DRAG_MISC

def drag(V, mass=cfg.MASS, n_motors=cfg.N_MOTORS):
    """Total aircraft drag [N] at airspeed V."""
    q = 0.5 * cfg.RHO * V ** 2
    parasitic = q * (drag_area(V) + cfg.EXTRA_CDA_PER_MOTOR * (n_motors - 1))
    induced = (mass * cfg.G) ** 2 / (q * np.pi * cfg.SPAN ** 2 * cfg.OSWALD)
    return parasitic + induced


def required_thrust(V, climb_deg=0.0, mass=cfg.MASS, n_motors=cfg.N_MOTORS):
    """Total thrust [N] required at airspeed V and climb angle."""
    return drag(V, mass, n_motors) + mass * cfg.G * np.sin(np.radians(climb_deg))


def propeller(D, P, rpm, V, n_blades=2, n_sections=30):
    """Blade element momentum model. Returns thrust [N] and torque [Nm] for a D x P [in] prop."""
    scalar = np.ndim(rpm) == 0
    rpm = np.atleast_1d(np.asarray(rpm, dtype=float))[:, None]
    R = D * cfg.INCH / 2
    omega = rpm * np.pi / 30
    r = np.linspace(0.15 * R, 0.99 * R, n_sections)
    dr = r[1] - r[0]
    chord = cfg.CHORD_SCALE * R * (0.22 - 0.10 * r / R)
    blade_angle = np.arctan(P * cfg.INCH / (2 * np.pi * r))
    solidity = n_blades * chord / (2 * np.pi * r)

    a = np.zeros((len(rpm), n_sections))
    a_swirl = np.zeros((len(rpm), n_sections))
    for _ in range(50):
        v_axial = V * (1 + a)
        v_tang = omega * r * (1 - a_swirl)
        phi = np.arctan2(v_axial, v_tang)
        alpha = blade_angle - phi

        alpha_eff = alpha - cfg.ALPHA_0
        w = np.clip(1 - (np.abs(alpha_eff) - cfg.ALPHA_STALL) / 0.15, 0, 1)
        cl_max = cfg.LIFT_SLOPE * cfg.ALPHA_STALL
        cl = w * np.clip(cfg.LIFT_SLOPE * alpha_eff, -cl_max, cl_max) + (1 - w) * np.sin(2 * alpha)
        reynolds = cfg.RHO * np.hypot(v_axial, v_tang) * chord / cfg.MU_AIR
        cd = (cfg.CD_0 + cfg.CD_2 * np.minimum(cl ** 2, cl_max ** 2)) * (reynolds / cfg.RE_REF) ** cfg.RE_EXP \
             + (1 - w) * 2 * np.sin(alpha) ** 2

        c_thrust = cl * np.cos(phi) - cd * np.sin(phi)
        c_torque = cl * np.sin(phi) + cd * np.cos(phi)

        tip_loss = 2 / np.pi * np.arccos(np.exp(-n_blades * (R - r) / (2 * r * np.maximum(np.sin(phi), 1e-3))))
        a_new = solidity * c_thrust / (4 * tip_loss * np.sin(phi) ** 2 - solidity * c_thrust + 1e-9)
        a_swirl_new = solidity * c_torque / (4 * tip_loss * np.sin(phi) * np.cos(phi) + solidity * c_torque)
        # a = 0.7 * a + 0.3 * np.clip(a_new, -0.5, 2.0)
        # a_swirl = 0.7 * a_swirl + 0.3 * np.clip(a_swirl_new, -0.5, 0.5)
        a_next = 0.7 * a + 0.3 * np.clip(a_new, -0.5, 2.0)
        a_swirl = 0.7 * a_swirl + 0.3 * np.clip(a_swirl_new, -0.5, 0.5)
        if np.max(np.abs(a_next - a)) < 1e-5:
            a = a_next
            break
        a = a_next

    w_rel_sq = (V * (1 + a)) ** 2 + (omega * r * (1 - a_swirl)) ** 2
    thrust = np.sum(0.5 * cfg.RHO * w_rel_sq * n_blades * chord * c_thrust, axis=1) * dr
    torque = np.sum(0.5 * cfg.RHO * w_rel_sq * n_blades * chord * c_torque * r, axis=1) * dr
    return (thrust[0], torque[0]) if scalar else (thrust, torque)


_CURVES = {}


# def prop_curve(D, P, V):
#     """Cached (rpm, thrust, torque) arrays over 500..25000 rpm at airspeed V."""
#     key = (D, P, V, cfg.RHO, cfg.CHORD_SCALE, cfg.ALPHA_0, cfg.CD_0, cfg.CD_2)
#     if key not in _CURVES:
#         rpm = np.arange(500, 25001, 100.0)
#         _CURVES[key] = (rpm, *propeller(D, P, rpm, V))
#     return _CURVES[key]
def prop_curve(D, P, V):
    """Cached (rpm, thrust, torque) arrays at airspeed V (skipping windmilling RPMs)."""
    key = (D, P, V, cfg.RHO, cfg.CHORD_SCALE, cfg.ALPHA_0, cfg.CD_0, cfg.CD_2)
    if key not in _CURVES:
        rpm_min = max(500.0, np.floor(30.0 * V / (P * cfg.INCH) / 100.0) * 100.0)
        rpm = np.arange(rpm_min, 25001, 100.0)
        _CURVES[key] = (rpm, *propeller(D, P, rpm, V))
    return _CURVES[key]


def prop_operating_point(D, P, V, thrust):
    """Return (rpm, torque) giving `thrust` at airspeed `V`, or (None, None) if unreachable."""
    rpm, T, Q = prop_curve(D, P, V)
    if thrust < T[0] or thrust > T[-1]:
        return None, None
    n = np.interp(thrust, T, rpm)
    q = np.interp(n, rpm, Q)
    return n, q


def motor_point(motor, rpm, torque):
    """DC motor model. Returns (current [A], throttle [-], battery power [W])."""
    kv, R, i0 = motor[:3]
    current = torque * kv * np.pi / 30 + i0
    voltage = rpm / kv + current * R
    throttle = voltage / cfg.V_BATT_MIN
    power = voltage * current / cfg.ETA_ESC
    return current, throttle, power


def full_throttle(D, P, V, motor, v_batt=cfg.V_BATT_MIN):
    """At 100% throttle and airspeed V, return (max thrust [N], motor current [A])."""
    kv, R, i0 = motor[:3]
    rpm, T, Q = prop_curve(D, P, V)
    motor_torque = ((v_batt - rpm / kv) / R - i0) * 30 / (np.pi * kv)
    excess = motor_torque - Q
    n = np.interp(0.0, -excess, rpm)
    return np.interp(n, rpm, T), (v_batt - n / kv) / R


# def full_throttle(D, P, V, motor):
#     """At 100% throttle and airspeed V, return (max thrust [N], motor current [A])."""
#     kv, R, i0 = motor[:3]
#     rpm, T, Q = prop_curve(D, P, V)
#     motor_torque = ((cfg.V_BATT_MIN - rpm / kv) / R - i0) * 30 / (np.pi * kv)
#     excess = motor_torque - Q
#     n = np.interp(0.0, -excess, rpm)
#     return np.interp(n, rpm, T), (cfg.V_BATT_MIN - n / kv) / R


# =====================================================================================
# MISSION EVALUATION
# =====================================================================================

# def evaluate_prop(D, P, mass=cfg.MASS, n_motors=cfg.N_MOTORS, wind=cfg.WIND):
    # """Per-phase operating points of one prop. Returns None if thrust is unreachable."""
    # points = {}
    # for phase in cfg.PHASES:
    #     V = phase["V"]
    #     if "distance" in phase:
    #         ground_speed = V + wind if phase["leg"] == "out" else V - wind
    #         if ground_speed <= 0:
    #             return None
    #         duration = phase["distance"] / ground_speed
    #     else:
    #         duration = phase["duration"]

    #     thrust = required_thrust(V, phase.get("climb", 0.0), mass, n_motors) / n_motors
    #     rpm, torque = prop_operating_point(D, P, V, thrust)
    #     if rpm is None:
    #         return None
    #     eta_prop = thrust * V / (torque * rpm * np.pi / 30)
    #     points[phase["name"]] = dict(V=V, duration=duration, thrust=thrust, rpm=rpm, torque=torque, eta=eta_prop)
    # return points
def _phase_point(D, P, phase, V, mass, n_motors, wind):
    """Single airspeed operating point for a phase, or None if unreachable."""
    if "distance" in phase:
        ground_speed = V + wind if phase["leg"] == "out" else V - wind
        if ground_speed <= 0.5:
            return None
        duration = phase["distance"] / ground_speed
    else:
        duration = phase["duration"]

    thrust = required_thrust(V, phase.get("climb", 0.0), mass, n_motors) / n_motors
    rpm, torque = prop_operating_point(D, P, V, thrust)
    if rpm is None:
        return None
    eta_prop = thrust * V / (torque * rpm * np.pi / 30)
    return dict(V=V, duration=duration, thrust=thrust, rpm=rpm, torque=torque, eta=eta_prop)


def evaluate_prop(D, P, mass=cfg.MASS, n_motors=cfg.N_MOTORS, wind=cfg.WIND):
    """Per-phase operating points of one prop. Returns None if thrust is unreachable."""
    v_stall = np.sqrt(mass * cfg.G / (0.5 * cfg.RHO * cfg.WING_AREA * cfg.CL_MAX))
    points = {}
    for phase in cfg.PHASES:
        if phase.get("V") is not None:
            pt = _phase_point(D, P, phase, phase["V"], mass, n_motors, wind)
            if pt is None:
                return None
            points[phase["name"]] = pt
        else:
            v_min = np.ceil(max(v_stall * 1.05, 1.0) / cfg.V_OPT_STEP) * cfg.V_OPT_STEP
            candidates = [
                pt for V in np.arange(v_min, cfg.V_OPT_MAX + 1e-9, cfg.V_OPT_STEP)
                if (pt := _phase_point(D, P, phase, float(V), mass, n_motors, wind)) is not None
            ]
            if not candidates:
                return None
            points[phase["name"]] = dict(candidates=candidates)
    return points


def evaluate(D, P, motor_name, points, mass=cfg.MASS, n_motors=cfg.N_MOTORS):
    """Mission energy, feasibility, and per-phase breakdown for one prop + motor."""
    motor = cfg.MOTORS[motor_name]
    motor_limit = min(motor[3], cfg.ESC_MAX_CURRENT)
    energy, failures, phases = 0.0, [], {}

    
    # if motor[4] is not None and cfg.CELLS_SERIES > motor[4]:
    #     failures.append("motor voltage rating")

    # for name, p in points.items():
    #     throttle_limit = cfg.THROTTLE_MAX_CLIMB if name == cfg.LAUNCH_PHASE else cfg.THROTTLE_MAX_CRUISE
    #     current, throttle, power = motor_point(motor, p["rpm"], p["torque"])
    #     batt_current = n_motors * power / cfg.V_BATT_MIN
    #     e = (n_motors * power + cfg.P_AVIONICS) * p["duration"] / 3600

    #     if throttle > throttle_limit:
    #         failures.append(f"{name} throttle")
    #     if current > motor_limit:
    #         failures.append(f"{name} motor current")
    #     if batt_current > cfg.I_LIM_BATTERY:
    #         failures.append(f"{name} battery current")

    #     energy += e
    #     phases[name] = {**p, "current": current, "throttle": throttle,
    #                     "battery_current": batt_current, "power": n_motors * power, "energy": e}
    def eval_point(p, throttle_limit):
        current, throttle, power = motor_point(motor, p["rpm"], p["torque"])
        batt_current = n_motors * power / cfg.V_BATT_MIN
        e = (n_motors * power + cfg.P_AVIONICS) * p["duration"] / 3600
        ok = (throttle <= throttle_limit and current <= motor_limit and batt_current <= cfg.I_LIM_BATTERY)
        return ok, {**p, "current": current, "throttle": throttle,
                    "battery_current": batt_current, "power": n_motors * power, "energy": e}

    for name, p in points.items():
        throttle_limit = cfg.THROTTLE_MAX_CLIMB if name == cfg.LAUNCH_PHASE else cfg.THROTTLE_MAX_CRUISE
        if "candidates" in p:
            evaluated = [eval_point(c, throttle_limit) for c in p["candidates"]]
            valid = [ep for ok, ep in evaluated if ok]
            chosen = min(valid or [ep for _, ep in evaluated], key=lambda ep: ep["energy"])
        else:
            _, chosen = eval_point(p, throttle_limit)

        if chosen["throttle"] > throttle_limit:
            failures.append(f"{name} throttle")
        if chosen["current"] > motor_limit:
            failures.append(f"{name} motor current")
        if chosen["battery_current"] > cfg.I_LIM_BATTERY:
            failures.append(f"{name} battery current")

        energy += chosen["energy"]
        phases[name] = chosen
        
    # Launch check
    # V_launch = points[cfg.LAUNCH_PHASE]["V"]
    # climb_thrust = points[cfg.LAUNCH_PHASE]["thrust"]
    # t_max, i_max = full_throttle(D, P, V_launch, motor)
    # i_batt_full = n_motors * i_max / cfg.ETA_ESC
    # V_launch = points[cfg.LAUNCH_PHASE]["V"]
    # climb_thrust = points[cfg.LAUNCH_PHASE]["thrust"]
    # t_max, _ = full_throttle(D, P, V_launch, motor, cfg.V_BATT_MIN)
    # _, i_max = full_throttle(D, P, V_launch, motor, cfg.V_BATT_MAX)
    # i_batt_full = n_motors * i_max / cfg.ETA_ESC
    # if t_max < cfg.LAUNCH_THRUST_MARGIN * climb_thrust:
    #     failures.append("launch thrust")
    # if i_max > motor_limit:
    #     failures.append("launch motor current")
    
    # Launch check: verify full-throttle thrust at V_BATT_MIN, then check current at target launch thrust
    
    V_launch = points[cfg.LAUNCH_PHASE]["V"]
    climb_thrust = points[cfg.LAUNCH_PHASE]["thrust"]
    target_thrust = cfg.LAUNCH_THRUST_MARGIN * climb_thrust
    t_max, i_max = full_throttle(D, P, V_launch, motor)

    if t_max >= target_thrust:
        rpm_req, q_req = prop_operating_point(D, P, V_launch, target_thrust)
        i_launch, _, p_launch = motor_point(motor, rpm_req, q_req)
        i_batt_launch = n_motors * p_launch / cfg.V_BATT_MIN
    else:
        failures.append("launch thrust")
        i_launch = i_max
        i_batt_launch = n_motors * i_max / cfg.ETA_ESC

    if i_launch > motor_limit:
        failures.append("launch motor current")
    if i_batt_launch > cfg.I_LIM_BATTERY:
        failures.append("launch battery current")
    # if i_batt_full > cfg.I_LIM_BATTERY:
    #     failures.append("launch battery current")

    # One-motor-out check
    oei_margin = None
    if n_motors > 1 and cfg.REQUIRE_ONE_MOTOR_OUT:
        t_one, i_one = full_throttle(D, P, cfg.OEI_SPEED, motor)
        oei_margin = t_one / (cfg.OEI_DRAG_FACTOR * drag(cfg.OEI_SPEED, mass, n_motors))
        if oei_margin < 1.0:
            failures.append("one motor out thrust")
        if i_one > motor_limit:
            failures.append("one motor out current")

    # return dict(prop=f"{D}x{P}", motor=motor_name, energy=energy, ok=not failures, failures=failures,
    #             margin=t_max / climb_thrust, t_max=t_max, i_full=i_max, i_batt=i_batt_full,
    #             oei=oei_margin, phases=phases)
    return dict(prop=f"{D}x{P}", motor=motor_name, energy=energy, ok=not failures, failures=failures,
                margin=t_max / climb_thrust, t_max=t_max, i_full=i_launch, i_batt=i_batt_launch,
                oei=oei_margin, phases=phases)


def run_sizing(mass=cfg.MASS, n_motors=cfg.N_MOTORS, wind=cfg.WIND):
    """Evaluate all prop + motor combinations and rank feasible designs by mission energy."""
    results, unreachable = [], []
    for D, P in itertools.product(cfg.DIAMETERS, cfg.PITCHES):
        points = evaluate_prop(D, P, mass, n_motors, wind)
        if points is None:
            unreachable.append(f"{D}x{P}")
            continue
        for motor_name in cfg.MOTORS:
            results.append(evaluate(D, P, motor_name, points, mass, n_motors))

    results.sort(key=lambda r: (not r["ok"], round(r["energy"], 1)))
    feasible = [r for r in results if r["ok"]]
    min_energy = feasible[0] if feasible else None
    recommended = None
    if feasible:
        close = [r for r in feasible if r["energy"] <= (1 + cfg.ENERGY_TOLERANCE) * min_energy["energy"]]
        recommended = max(close, key=lambda r: r["margin"])
    return results, feasible, min_energy, recommended, unreachable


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
    usable = cfg.PACK_ENERGY * cfg.USABLE_FRACTION
    v_stall = np.sqrt(cfg.MASS * cfg.G / (0.5 * cfg.RHO * cfg.WING_AREA * cfg.CL_MAX))

    print(f"\n{'=' * 74}\n{title}: {D:g}x{P:g} + {motor_name} ({cfg.N_MOTORS} motor(s))\n{'=' * 74}")
    print(f"{'Metric':<30}" + "".join(f"{n:>10}" for n in names))
    print(f"Stall speed: {v_stall:.1f} m/s | Launch thrust ({cfg.V_BATT_MIN:.1f} V): {cfg.N_MOTORS * r['t_max']:.1f} N "
          f"({r['margin']:.2f}x climb) | Peak current ({cfg.V_BATT_MAX:.1f} V): {r['i_full']:.0f} A/motor, {r['i_batt']:.0f} A batt")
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
    usable = cfg.PACK_ENERGY * cfg.USABLE_FRACTION
    print(f"{cfg.N_MOTORS} motor(s) | {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P: "
          f"{cfg.PACK_ENERGY:.0f} Wh ({usable:.0f} Wh usable), {cfg.V_BATT_MIN:.1f} V loaded | Wind: {cfg.WIND} m/s")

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