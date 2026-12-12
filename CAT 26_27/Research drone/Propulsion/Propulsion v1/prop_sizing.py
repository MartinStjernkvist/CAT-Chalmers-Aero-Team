#%%
"""
Propeller and motor sizing for the sea rescue research drone.

For every combination of propeller (diameter x pitch) and motor (1 or more identical motors), the script
  1. computes the thrust needed in each mission phase (from a drag model),
  2. finds the propeller RPM and torque that give that thrust (blade element momentum model),
  3. computes motor current, throttle and electrical power (DC motor model),
  4. sums the energy used over the whole mission,
  5. checks that the motor can deliver enough thrust at launch at full throttle,
  6. with several motors, optionally checks that the drone can still fly home on one motor.

At the end, all intermediate results (drag, propeller, motor, power chain, energy) are printed phase by phase
for the recommended configuration, or for the one set in SHOW_CONFIG.

Wind: WIND sets a steady wind along the route. Transit legs are given as distances, so their duration
follows from the ground speed. Phases with airspeed None are flown at the airspeed that gives the lowest
energy for that prop + motor in that wind (searched over OPTIMISE_SPEEDS).

Configurations that break a limit are marked infeasible (the "fails" column says which limit).
The feasible ones are ranked by mission energy.
Edit the INPUTS section and run:  python prop_sizing.py
"""
import itertools
import numpy as np

INCH = 0.0254       # m
MU_AIR = 1.81e-5    # dynamic viscosity of air [Pa s]

# =====================================================================================
# INPUTS
# =====================================================================================

# --- Aircraft ---
MASS = 4.0              # takeoff mass [kg]
G = 9.81                # gravity [m/s2]
RHO = 1.225             # air density [kg/m3]

# Wing geometry (approximation of the revised design, 2026-11-16)
SPAN = 2.8              # wingspan [m]
WING_AREA = 0.44      # projected wing area (top view) [m2]
MAC = 0.2               # mean aerodynamic chord [m] (sets the Reynolds number for skin friction)
THICKNESS_RATIO = 0.1   # max thickness / chord
OSWALD = 0.80           # Oswald (span) efficiency, typical for a swept flying wing
CL_MAX = 0.9            # rough max lift coefficient of a reflexed flying-wing airfoil (stall warning only)
S_wet = 0.9             # wetted area of a wing, + centre section, fin, winglets) [m2]

# Parasitic drag by component build-up (Raymer): CdA = Cf * FF * S_wet * misc
#   Cf    = 0.455 / log10(Re)^2.58                  (turbulent flat plate, computed at each airspeed)
#   FF    = 1 + 2 (t/c) + 100 (t/c)^4               (form factor, max thickness at about 30 % chord)
DRAG_MISC = 1.1        # +10 % for interference, motor, antennas, gaps

# --- Number of motors ---
N_MOTORS = 1            # identical motor + prop + ESC units sharing the thrust (1 = single pusher, 2 = twin)
EXTRA_CDA_PER_MOTOR = 0.0004  # drag area of each extra motor nacelle/mount [m2] (wing-mounted twin)
REQUIRE_ONE_MOTOR_OUT = True  # with N_MOTORS > 1: must the drone fly on one motor?
OEI_SPEED = 23          # airspeed to hold on one motor [m/s] (return speed)
OEI_DRAG_FACTOR = 1.15  # extra drag from trimming out the yaw of the asymmetric thrust (+15 %)

# --- Battery (Amprius cells) ---
CELLS_SERIES = 4        # S: cells in series (4S, 6S, ...). Sets the voltage
CELLS_PARALLEL = 3      # P: packs/cells in parallel. Sets capacity and current capability
CELL_ENERGY = 36.04     # energy per cell [Wh] (label: 10.6 Ah, 3.40 V)
V_CELL_MIN = 3.2        # cell voltage under load late in the flight [V] (worst case for throttle)
V_CELL_NOM = 3.4        # nominal cell voltage [V]
CELL_PULSE_CURRENT = 30 # current per cell for <= 30 s [A]. Worst case SA03 (1C cell) is rated 35 A, SA08 86 A
USABLE_FRACTION = 0.8   # share of pack energy that can be used (reserve + ageing)

V_BATT_MIN = CELLS_SERIES * V_CELL_MIN
V_BATT_NOM = CELLS_SERIES * V_CELL_NOM
PACK_ENERGY = CELLS_SERIES * CELLS_PARALLEL * CELL_ENERGY

# --- Electronics ---
ETA_ESC = 0.95          # ESC efficiency
ESC_MAX_CURRENT = 80    # current rating of each ESC [A] (Skywalker 80A in stock), one ESC per motor
P_AVIONICS = 15         # power for flight controller, cameras, modem, servos [W]
I_LIM_BATTERY = CELL_PULSE_CURRENT * CELLS_PARALLEL  # max total current from the battery (all motors) [A]

# --- Motors: name: (Kv [rpm/V], winding resistance [ohm], no-load current [A], max current [A], max cells S) ---
# max cells = highest series cell count the manufacturer allows (None = not checked, see the datasheet)
MOTORS = {
    # T-Motor AT2820 long shaft, 139 g (no-load current at 10 V, max = 180 s peak, 3-4S)
    "AT2820 880":  (880,  0.039, 1.6, 45, 4),
    "AT2820 1050": (1050, 0.028, 2.0, 65, 4),
    "AT2820 1250": (1250, 0.016, 2.7, 70, 4),
    # T-Motor AT2814 long shaft, 108 g (no-load at 10 V, max = 180 s peak)
    "AT2814 900":  (900,  0.082, 1.2, 45, None),   # R looks high on the datasheet, double-check
    "AT2814 1050": (1050, 0.035, 1.5, 50, None),
    "AT2814 1200": (1200, 0.026, 1.8, 55, None),
    # Hobbywing Skywalker 2814 SL, 114 g (no-load at 14.8 V, max = only about 40 s, 3-4S)
    "SW2814 1000": (1000, 0.029, 2.0, 55, 4),
    "SW2814 1250": (1250, 0.0197, 2.98, 75, 4),
    # T-Motor AT3520 long shaft, about 220 g (no-load at 10 V, max = 180 s peak)
    "AT3520 550":  (550,  0.031, 1.1, 50, 6),
    "AT3520 720":  (720,  0.020, 1.6, 70, 5),
    "AT3520 850":  (850,  0.014, 2.0, 70, 4),
    # SunnySky X3520 V3, about 200-210 g (no-load at 10 V, max = 30 s rating)
    "X3520 520":   (520,  0.030, 1.1, 70, 6),
    "X3520 720":   (720,  0.019, 1.4, 72, 5),
    "X3520 880":   (880,  0.015, 2.0, 84, 4),
    # 6S motors around 600 Kv
    "AT3530 580":  (580,  0.018, 1.9, 65, 6),   # T-Motor, 298 g, max = 180 s peak
    "X3525 650":   (650,  0.0152, 1.6, 90, 6),  # SunnySky V3, 252 g, max = 30 s rating
}

# --- Propellers to test [inch] ---
DIAMETERS = [9, 10, 11, 12, 13]
PITCHES = [6, 7, 8, 9, 10]   # P/D > 1 left out: outside the calibration data and hardly available as folding props

# --- Wind ---
# Steady wind along the route [m/s]. Positive = tailwind on the way out (so headwind on the way home),
# negative = headwind out (tailwind home). Ground speed = airspeed + WIND out, airspeed - WIND home.
WIND = 0

# --- Mission phases ---
#   V        airspeed [m/s], or None = choose the airspeed with the lowest energy (from OPTIMISE_SPEEDS)
#   climb    climb angle [deg] (0 if left out)
#   duration time-based phase [s], or
#   distance transit leg [m], duration = distance / ground speed
#   leg      "out" or "home" for transit legs (sets the sign of the wind)
PHASES = [
    dict(name="sprint", V=35,   distance=44e3, leg="out"),    # 44 km out at sprint speed
    dict(name="loiter", V=17,   duration=40 * 60),            # 40 min loiter
    dict(name="return", V=17, distance=44e3, leg="home"),   # 44 km back at the most efficient airspeed
    dict(name="climb",  V=18,   climb=15, duration=30),       # climb after launch
]
LAUNCH_PHASE = "climb"      # phase used for the launch thrust check (launcher exit speed)
# 18 m/s launch: gives some margin to the CL_MAX stall warning (CL ~0.64 at 15 m/s and 4 kg).

OPTIMISE_SPEEDS = np.arange(18, 36, 2.0)  # airspeeds tried for phases with V=None [m/s]
MIN_GROUND_SPEED = 3        # transit legs must make at least this ground speed [m/s]

# --- Feasibility limits ---
THROTTLE_MAX_CRUISE = 0.85  # max throttle in sprint/loiter/return (headroom for wind and gusts)
THROTTLE_MAX_CLIMB = 0.80   # max throttle in the launch climb
LAUNCH_THRUST_MARGIN = 1.3  # full-throttle thrust at launch speed must be >= 1.3 x the climb thrust

# --- Ranking ---
ENERGY_TOLERANCE = 0.02     # options within 2 % of the lowest energy count as equal -> pick most launch thrust
ROWS_TO_SHOW = 25           # number of table rows to print (None = all)

# --- Detailed breakdown ---
# Configuration to show all intermediate results for: (diameter [in], pitch [in], motor name from MOTORS).
# None = the recommended configuration. Any prop size works, also ones outside DIAMETERS / PITCHES.
SHOW_CONFIG = None          # e.g. (11, 9, "X3520 880")

# --- Propeller model calibration ---
# Fitted with calibrate_prop.py to UIUC wind tunnel data for 8 APC Thin Electric props (9x6 to 11x10).
# Cross-check: predicts the SSRS 10x7 folding prop within a few percent (it was not used in the fit).
LIFT_SLOPE = 5.7              # blade section lift slope [1/rad] (fixed, thin airfoil value)
ALPHA_STALL = np.radians(11)          # stall angle [rad] (about 11 deg)
CD_0, CD_2 = 0.007384, 0.06641  # blade section drag: Cd = CD_0 + CD_2 * Cl^2 (at the reference Reynolds number)
RE_REF, RE_EXP = 1.4e5, -0.5  # drag scales with (Re / RE_REF)^RE_EXP (more drag on small, slow blades)
CHORD_SCALE = 1.133           # scales the generic chord distribution (blade width)
ALPHA_0 = -0.01972            # zero-lift angle [rad] (negative for cambered blades)

# =====================================================================================
# MODELS
# =====================================================================================

def drag_area(V):
    """Parasitic drag area CdA [m2] at airspeed V from the component build-up (see INPUTS)."""
    reynolds = RHO * V * MAC / MU_AIR
    cf = 0.455 / np.log10(reynolds)**2.58
    form_factor = 1 + 2 * THICKNESS_RATIO + 100 * THICKNESS_RATIO**4
    return cf * form_factor * S_wet * DRAG_MISC


def lift_coefficient(V):
    """Lift coefficient needed to carry the weight at airspeed V."""
    return MASS * G / (0.5 * RHO * V**2 * WING_AREA)


def drag_parts(V):
    """Parasitic drag (grows with speed) and induced drag (cost of lift, falls with speed) [N] at airspeed V."""
    q = 0.5 * RHO * V**2
    parasitic = q * (drag_area(V) + EXTRA_CDA_PER_MOTOR * (N_MOTORS - 1))
    induced = (MASS * G)**2 / (q * np.pi * SPAN**2 * OSWALD)
    return parasitic, induced


def drag(V):
    """Aircraft drag [N] at airspeed V."""
    return sum(drag_parts(V))


def stall_speed():
    """Airspeed [m/s] where level flight needs CL_MAX."""
    return np.sqrt(MASS * G / (0.5 * RHO * WING_AREA * CL_MAX))


def required_thrust(V, climb_deg):
    """Thrust [N] needed to fly at airspeed V with the given climb angle."""
    return drag(V) + MASS * G * np.sin(np.radians(climb_deg))


def propeller(D, P, rpm, V, n_blades=2, n_sections=30):
    """Blade element momentum model. Returns thrust [N] and torque [Nm] of a D x P [inch] prop.

    The blade is cut into radial sections. Each section works like a small wing: its angle of attack
    follows from the blade angle (set by the pitch) and the inflow (airspeed + rotation + induced flow).
    Lift and drag of all sections are summed. The induced flow is found by iterating the momentum balance.
    """
    scalar = np.ndim(rpm) == 0
    rpm = np.atleast_1d(np.asarray(rpm, dtype=float))[:, None]   # several rpm values are solved at once
    R = D * INCH / 2
    omega = rpm * np.pi / 30
    r = np.linspace(0.15 * R, 0.99 * R, n_sections)
    dr = r[1] - r[0]
    chord = CHORD_SCALE * R * (0.22 - 0.10 * r / R)   # typical thin electric prop chord distribution
    blade_angle = np.arctan(P * INCH / (2 * np.pi * r))
    solidity = n_blades * chord / (2 * np.pi * r)

    a = np.zeros((len(rpm), n_sections))        # axial induction (how much the prop speeds up the air)
    a_swirl = np.zeros((len(rpm), n_sections))  # tangential induction (swirl)
    for _ in range(80):
        v_axial = V * (1 + a)
        v_tang = omega * r * (1 - a_swirl)
        phi = np.arctan2(v_axial, v_tang)             # inflow angle
        alpha = blade_angle - phi                     # angle of attack

        # Lift and drag of a section. Attached flow up to stall, then blends into flat-plate behaviour.
        alpha_eff = alpha - ALPHA_0                   # cambered blade: lift is zero at ALPHA_0
        w = np.clip(1 - (np.abs(alpha_eff) - ALPHA_STALL) / 0.15, 0, 1)
        cl_max = LIFT_SLOPE * ALPHA_STALL
        cl = w * np.clip(LIFT_SLOPE * alpha_eff, -cl_max, cl_max) + (1 - w) * np.sin(2 * alpha)
        reynolds = RHO * np.hypot(v_axial, v_tang) * chord / MU_AIR
        cd = (CD_0 + CD_2 * np.minimum(cl**2, cl_max**2)) * (reynolds / RE_REF)**RE_EXP \
             + (1 - w) * 2 * np.sin(alpha)**2

        # Force coefficients in thrust (normal) and torque (tangential) direction
        c_thrust = cl * np.cos(phi) - cd * np.sin(phi)
        c_torque = cl * np.sin(phi) + cd * np.cos(phi)

        # Prandtl tip loss and momentum balance -> new induction factors (relaxed for stability)
        tip_loss = 2 / np.pi * np.arccos(np.exp(-n_blades * (R - r) / (2 * r * np.maximum(np.sin(phi), 1e-3))))
        a_new = solidity * c_thrust / (4 * tip_loss * np.sin(phi)**2 - solidity * c_thrust + 1e-9)
        a_swirl_new = solidity * c_torque / (4 * tip_loss * np.sin(phi) * np.cos(phi) + solidity * c_torque)
        a = 0.7 * a + 0.3 * np.clip(a_new, -0.5, 2)
        a_swirl = 0.7 * a_swirl + 0.3 * np.clip(a_swirl_new, -0.5, 0.5)

    w_rel_sq = (V * (1 + a))**2 + (omega * r * (1 - a_swirl))**2
    thrust = np.sum(0.5 * RHO * w_rel_sq * n_blades * chord * c_thrust, axis=1) * dr
    torque = np.sum(0.5 * RHO * w_rel_sq * n_blades * chord * c_torque * r, axis=1) * dr
    return (thrust[0], torque[0]) if scalar else (thrust, torque)


_CURVES = {}


def prop_curve(D, P, V):
    """Thrust and torque of a prop over a fine rpm grid at airspeed V (computed once, then reused).

    Solving the model for all rpm values in one go and interpolating is much faster than calling it
    again and again inside a search, and with a 100 rpm grid the interpolation error is negligible.
    25 000 rpm is well above anything these motors reach at 4-6S (about 17 000 rpm at most).
    The cache key includes the calibration values, so changing them gives fresh curves.
    """
    key = (D, P, V, RHO, LIFT_SLOPE, ALPHA_STALL, CD_0, CD_2, RE_REF, RE_EXP, CHORD_SCALE, ALPHA_0)
    if key not in _CURVES:
        rpm = np.arange(500, 25001, 100.0)
        _CURVES[key] = (rpm, *propeller(D, P, rpm, V))
    return _CURVES[key]


def rpm_for_thrust(D, P, V, thrust):
    """RPM at which the prop gives the required thrust (interpolated on the prop curve). None if not reachable."""
    rpm, T, _ = prop_curve(D, P, V)
    if T[-1] < thrust:
        return None
    i = max(np.argmax(T >= thrust), 1)              # first grid point above the required thrust
    return rpm[i - 1] + (thrust - T[i - 1]) / (T[i] - T[i - 1]) * (rpm[i] - rpm[i - 1])


def motor_point(motor, rpm, torque):
    """DC motor model. Returns current [A], throttle [-] and electrical power from battery [W]."""
    kv, R, i0 = motor[:3]
    current = torque * kv * np.pi / 30 + i0        # torque constant Kt = 30 / (pi * Kv)
    voltage = rpm / kv + current * R               # back-EMF + resistive drop
    throttle = voltage / V_BATT_MIN
    power = voltage * current / ETA_ESC
    return current, throttle, power


def full_throttle(D, P, V, motor):
    """Prop + motor at 100 % throttle and airspeed V: find the RPM where motor torque = prop torque.
    Returns max thrust [N] and current [A]."""
    kv, R, i0 = motor[:3]
    rpm, T, Q = prop_curve(D, P, V)
    motor_torque = ((V_BATT_MIN - rpm / kv) / R - i0) * 30 / (np.pi * kv)
    excess = motor_torque - Q                       # positive while the motor can still speed up
    i = np.argmax(excess <= 0)                      # first grid point where the prop takes all the torque
    if i == 0:
        n = rpm[0]
    else:
        n = rpm[i - 1] + excess[i - 1] / (excess[i - 1] - excess[i]) * (rpm[i] - rpm[i - 1])
    return np.interp(n, rpm, T), (V_BATT_MIN - n / kv) / R

# =====================================================================================
# EVALUATION
# =====================================================================================

def phase_options(phase):
    """Airspeeds to try in a phase, with the duration each gives: list of (V, duration)."""
    speeds = OPTIMISE_SPEEDS if phase["V"] is None else [phase["V"]]
    options = []
    for V in speeds:
        if "distance" in phase:
            ground_speed = V + WIND if phase["leg"] == "out" else V - WIND
            if ground_speed < MIN_GROUND_SPEED:
                continue
            options.append((V, phase["distance"] / ground_speed))
        else:
            options.append((V, phase["duration"]))
    return options


def evaluate_prop(D, P):
    """Operating points of ONE prop in each phase.

    Returns {phase name: [(V, duration, thrust, rpm, torque, prop efficiency), ...]} with one entry per
    airspeed tried (one for fixed-speed phases). With several motors each prop gives its share of the
    thrust. Returns None if the prop cannot reach the thrust in some phase at any airspeed.
    """
    points = {}
    for phase in PHASES:
        options = []
        for V, duration in phase_options(phase):
            thrust = required_thrust(V, phase.get("climb", 0)) / N_MOTORS
            rpm = rpm_for_thrust(D, P, V, thrust)
            if rpm is None:
                continue
            torque = propeller(D, P, rpm, V)[1]
            eta_prop = thrust * V / (torque * rpm * np.pi / 30)
            options.append((V, duration, thrust, rpm, torque, eta_prop))
        if not options:
            return None
        points[phase["name"]] = options
    return points


def evaluate(D, P, motor_name, points):
    """Mission energy, feasibility and per-phase results for one prop + motor combination.

    Current limits: each motor's current must stay under the motor rating and its own ESC rating.
    The battery delivers the total for all motors: N_MOTORS x (electrical power / battery voltage).
    In phases with several airspeeds, the lowest-energy airspeed that breaks no limit is used
    (or the lowest-energy one if they all break a limit).
    """
    motor = MOTORS[motor_name]
    motor_limit = min(motor[3], ESC_MAX_CURRENT)
    energy, failures, phases = 0.0, [], {}
    if motor[4] is not None and CELLS_SERIES > motor[4]:
        failures.append("motor voltage rating")

    for name, options in points.items():
        throttle_limit = THROTTLE_MAX_CLIMB if name == LAUNCH_PHASE else THROTTLE_MAX_CRUISE
        best = None
        for V, duration, thrust, rpm, torque, eta_prop in options:
            current, throttle, power = motor_point(motor, rpm, torque)
            battery_current = N_MOTORS * power / V_BATT_MIN
            e = (N_MOTORS * power + P_AVIONICS) * duration / 3600
            fails = []
            if throttle > throttle_limit:
                fails.append(f"{name} throttle")
            if current > motor_limit:
                fails.append(f"{name} motor current")
            if battery_current > I_LIM_BATTERY:
                fails.append(f"{name} battery current")
            option = (bool(fails), e, fails, dict(V=V, duration=duration, thrust=thrust, rpm=rpm, torque=torque,
                                                  eta=eta_prop, current=current, throttle=throttle,
                                                  battery_current=battery_current, power=N_MOTORS * power,
                                                  energy=e))
            if best is None or option[:2] < best[:2]:
                best = option
        energy += best[1]
        failures += best[2]
        phases[name] = best[3]

    # Launch check: all motors at full throttle at launch airspeed
    V_launch, _, climb_thrust = points[LAUNCH_PHASE][0][:3]     # climb_thrust is per prop
    t_max, i_max = full_throttle(D, P, V_launch, motor)
    i_batt_full = N_MOTORS * i_max / ETA_ESC                     # at full throttle motor voltage = battery voltage
    if t_max < LAUNCH_THRUST_MARGIN * climb_thrust:
        failures.append("launch thrust")
    if i_max > motor_limit:
        failures.append("launch motor current")
    if i_batt_full > I_LIM_BATTERY:
        failures.append("launch battery current")

    # One motor out: the remaining motor at full throttle must hold OEI_SPEED (with extra trim drag)
    oei_margin = None
    if N_MOTORS > 1 and REQUIRE_ONE_MOTOR_OUT:
        t_one, i_one = full_throttle(D, P, OEI_SPEED, motor)
        oei_margin = t_one / (OEI_DRAG_FACTOR * drag(OEI_SPEED))
        if oei_margin < 1:
            failures.append("one motor out thrust")
        if i_one > motor_limit:
            failures.append("one motor out current")

    return dict(prop=f"{D}x{P}", motor=motor_name, energy=energy, ok=not failures, failures=failures,
                margin=t_max / climb_thrust, t_max=t_max, i_full=i_max, i_batt=i_batt_full, oei=oei_margin,
                phases=phases)


def run_sizing():
    """Evaluate all prop + motor combinations. Returns results sorted by rank."""
    results, unreachable = [], []
    for D, P in itertools.product(DIAMETERS, PITCHES):
        points = evaluate_prop(D, P)
        if points is None:
            unreachable.append(f"{D}x{P}")
            continue
        for motor_name in MOTORS:
            results.append(evaluate(D, P, motor_name, points))

    # Rank: feasible first, then lowest energy
    results.sort(key=lambda r: (not r["ok"], round(r["energy"], 1)))
    feasible = [r for r in results if r["ok"]]
    min_energy = feasible[0] if feasible else None
    recommended = None
    if feasible:
        close = [r for r in feasible if r["energy"] <= (1 + ENERGY_TOLERANCE) * min_energy["energy"]]
        recommended = max(close, key=lambda r: r["margin"])
    return results, feasible, min_energy, recommended, unreachable


def explain(D, P, motor_name, title):
    """Print every intermediate result of one prop + motor combination, phase by phase."""
    if motor_name not in MOTORS:
        print(f"\nSHOW_CONFIG: motor '{motor_name}' is not in MOTORS")
        return
    points = evaluate_prop(D, P)
    if points is None:
        print(f"\n{D}x{P} cannot reach the required thrust in every phase")
        return
    r = evaluate(D, P, motor_name, points)
    kv, R = MOTORS[motor_name][:2]
    names = [p["name"] for p in PHASES]
    defs = {p["name"]: p for p in PHASES}
    ph = [r["phases"][n] for n in names]
    W = MASS * G
    usable = PACK_ENERGY * USABLE_FRACTION

    # Derived values per phase (totals for all motors unless the label says "per motor")
    rows = {n: {} for n in names}
    for n, p in zip(names, ph):
        d, V = defs[n], p["V"]
        x = rows[n]
        x["ground"] = (V + WIND if d["leg"] == "out" else V - WIND) if "distance" in d else None
        x["CL"] = lift_coefficient(V)
        x["Re"] = RHO * V * MAC / MU_AIR
        x["D_par"], x["D_ind"] = drag_parts(V)
        q = 0.5 * RHO * V**2
        x["CD0"], x["CDi"] = x["D_par"] / (q * WING_AREA), x["D_ind"] / (q * WING_AREA)
        x["CD"] = x["CD0"] + x["CDi"]
        x["climb_force"] = W * np.sin(np.radians(d.get("climb", 0)))
        x["thrust"] = N_MOTORS * p["thrust"]
        x["voltage"] = p["throttle"] * V_BATT_MIN
        x["P_air"] = x["thrust"] * V
        x["P_shaft"] = N_MOTORS * p["torque"] * p["rpm"] * np.pi / 30
        x["P_motor"] = N_MOTORS * x["voltage"] * p["current"]
        x["E_av"] = P_AVIONICS * p["duration"] / 3600

    line = "=" * 78
    print(f"\n{line}\n{title}: {D:g}x{P:g} prop + {motor_name}, "
          f"{N_MOTORS} motor{'s' if N_MOTORS > 1 else ''}\n{line}")
    wind_text = ("calm air" if WIND == 0 else f"{abs(WIND)} m/s, "
                 + ("tailwind out / headwind home" if WIND > 0 else "headwind out / tailwind home"))
    print(f"Mass {MASS} kg, wind {wind_text}, {CELLS_SERIES}S{CELLS_PARALLEL}P battery "
          f"({V_BATT_MIN:.1f} V loaded, {usable:.0f} Wh usable)")
    print(f"Motor: Kv {kv} rpm/V, R {R * 1000:.0f} mOhm, I0 {MOTORS[motor_name][2]} A, "
          f"max {MOTORS[motor_name][3]} A (ESC {ESC_MAX_CURRENT} A)")

    def row(label, values, fmt):
        cells = [f"{'-':>9}" if v is None else f"{v:>9{fmt}}" for v in values]
        print(f"  {label:<30}" + "".join(cells))

    def section(title):
        print(f"\n{title}")

    print(f"\n{'':<32}" + "".join(f"{n:>9}" for n in names))
    section("Flight")
    row("Airspeed [m/s]", [p["V"] for p in ph], ".1f")
    row("Ground speed [m/s]", [rows[n]["ground"] for n in names], ".1f")
    row("Duration [min]", [p["duration"] / 60 for p in ph], ".1f")
    row("Climb angle [deg]", [defs[n].get("climb", 0) for n in names], ".0f")

    section("Aerodynamics")
    row("Lift coefficient CL [-]", [rows[n]["CL"] for n in names], ".2f")
    row("Reynolds number (MAC) [-]", [rows[n]["Re"] for n in names], ".2e")
    row("Parasitic drag coeff. CD0 [-]", [rows[n]["CD0"] for n in names], ".4f")
    row("Induced drag coeff. CDi [-]", [rows[n]["CDi"] for n in names], ".4f")
    row("Total drag coeff. CD [-]", [rows[n]["CD"] for n in names], ".4f")
    row("Lift-to-drag L/D [-]", [rows[n]["CL"] / rows[n]["CD"] for n in names], ".1f")
    row("Parasitic drag [N]", [rows[n]["D_par"] for n in names], ".2f")
    row("Induced drag [N]", [rows[n]["D_ind"] for n in names], ".2f")
    row("Weight component W sin(g) [N]", [rows[n]["climb_force"] for n in names], ".2f")
    row("Required thrust [N]", [rows[n]["thrust"] for n in names], ".2f")

    section("Propeller (per motor)")
    row("Speed [rpm]", [p["rpm"] for p in ph], ".0f")
    row("Torque [Nm]", [p["torque"] for p in ph], ".3f")
    row("Propeller efficiency [%]", [100 * p["eta"] for p in ph], ".1f")

    section("Motor and ESC (per motor)")
    row("Motor voltage [V]", [rows[n]["voltage"] for n in names], ".2f")
    row("Motor current [A]", [p["current"] for p in ph], ".1f")
    row("Throttle [%]", [100 * p["throttle"] for p in ph], ".0f")
    row("Motor efficiency [%]", [100 * rows[n]["P_shaft"] / rows[n]["P_motor"] for n in names], ".1f")
    row("ESC efficiency [%]", [100 * ETA_ESC] * len(names), ".1f")

    section("Power chain (all motors)")
    row("Power to air T*V [W]", [rows[n]["P_air"] for n in names], ".0f")
    row("Shaft power [W]", [rows[n]["P_shaft"] for n in names], ".0f")
    row("Motor input power [W]", [rows[n]["P_motor"] for n in names], ".0f")
    row("Battery power, propulsion [W]", [p["power"] for p in ph], ".0f")
    row("Battery current [A]", [p["battery_current"] for p in ph], ".1f")
    row("Total efficiency T*V/P_batt [%]", [100 * rows[n]["P_air"] / p["power"] for n, p in zip(names, ph)], ".1f")
    row("Thrust per battery watt [g/W]", [rows[n]["thrust"] / G * 1000 / p["power"] for n, p in zip(names, ph)],
        ".2f")

    section("Energy")
    row("Propulsion [Wh]", [p["energy"] - rows[n]["E_av"] for n, p in zip(names, ph)], ".1f")
    row(f"Avionics, {P_AVIONICS} W [Wh]", [rows[n]["E_av"] for n in names], ".1f")
    row("Phase total [Wh]", [p["energy"] for p in ph], ".1f")
    verdict = "fits" if r["energy"] <= usable else "DOES NOT FIT"
    print(f"\n  Mission total {r['energy']:.0f} Wh of {usable:.0f} Wh usable -> {verdict}")

    v_stall = stall_speed()
    v_launch = r["phases"][LAUNCH_PHASE]["V"]
    limit_motor = min(MOTORS[motor_name][3], ESC_MAX_CURRENT)
    print("\nStall and launch")
    print(f"  {'Stall speed (CL_MAX ' + str(CL_MAX) + ')':<36}{v_stall:7.1f} m/s")
    print(f"  {'Launch speed':<36}{v_launch:7.1f} m/s  ({v_launch / v_stall:.2f} x stall)")
    print(f"  {'Full-throttle thrust at launch':<36}{N_MOTORS * r['t_max']:7.1f} N    "
          f"({r['margin']:.2f} x climb thrust, need {LAUNCH_THRUST_MARGIN})")
    print(f"  {'Full-throttle current per motor':<36}{r['i_full']:7.0f} A    (limit {limit_motor} A)")
    print(f"  {'Full-throttle battery current':<36}{r['i_batt']:7.0f} A    (limit {I_LIM_BATTERY} A)")
    if r["oei"] is not None:
        print(f"  {'One motor out at ' + str(OEI_SPEED) + ' m/s':<36}{r['oei']:7.2f} x required thrust")
    high_cl = [n for n in names if rows[n]["CL"] > CL_MAX]
    if high_cl:
        print(f"  WARNING: CL above CL_MAX in {', '.join(high_cl)}")

    print("\nLimits: " + (", ".join(r["failures"]) if r["failures"] else "all OK"))


def main():
    usable = PACK_ENERGY * USABLE_FRACTION

    # Sanity check of the propeller model against the SSRS wind tunnel data (10x7 folding, real diameter 9.2 in)
    for V, thrust, measured in [(35, 1.25, 12300), (15, 0.61, 6000)]:
        rpm = rpm_for_thrust(9.2, 7, V, thrust)
        print(f"Check {V} m/s, {thrust} N: model {rpm:.0f} rpm (measured ~{measured} rpm)")

    print(f"\n{N_MOTORS} motor(s). {CELLS_SERIES}S{CELLS_PARALLEL}P battery: {PACK_ENERGY:.0f} Wh, "
          f"{V_BATT_MIN:.1f} V loaded, battery current limit {I_LIM_BATTERY:.0f} A, ESC {ESC_MAX_CURRENT} A per motor")
    print(f"Mass {MASS} kg, span {SPAN} m, wing area {WING_AREA:.3f} m2, CdA at 35 m/s {drag_area(35):.4f} m2")
    wind_text = ("calm air" if WIND == 0 else
                 f"{abs(WIND)} m/s wind, " + ("tailwind out / headwind home" if WIND > 0 else "headwind out / tailwind home"))
    print(f"Wind: {wind_text}")
    results, feasible, min_energy, recommended, unreachable = run_sizing()

    # Table (compact: throttle per phase; full per-phase details are printed for the recommended option)
    oei_col = N_MOTORS > 1 and REQUIRE_ONE_MOTOR_OUT
    short = {"throttle": "thr", "battery current": "Ibat", "motor current": "Imot",
             "motor voltage rating": "voltage", "one motor out": "OEI"}
    phase_names = [p["name"] for p in PHASES]
    print(f"\n{'Prop':>6} {'Motor':>12} {'E[Wh]':>6} {'Tmax/T':>6} {'Ifull':>5} {'Ibat':>4}"
          + (f" {'OEI':>4}" if oei_col else "")
          + " | " + " ".join(f"{n[:6]:>6}" for n in phase_names) + " | fails")
    shown = results[:ROWS_TO_SHOW]
    if recommended and recommended not in shown:
        shown.append(recommended)
    for r in shown:
        thr = " ".join(f"{r['phases'][n]['throttle']:6.2f}" for n in phase_names)
        tag = (" <= MIN ENERGY" if r is min_energy else "") + (" <= RECOMMENDED" if r is recommended else "")
        fails = []
        for f in r["failures"]:
            for k, v in short.items():
                f = f.replace(k, v)
            fails.append(f)
        oei = f" {r['oei']:4.2f}" if oei_col else ""
        print(f"{r['prop']:>6} {r['motor']:>12} {r['energy']:6.1f} {r['margin']:6.2f} {r['i_full']:5.0f} "
              f"{r['i_batt']:4.0f}{oei} | {thr} | {', '.join(fails) or '-'}{tag}")
    print("Phase columns = throttle. Tmax/T = launch thrust margin, Ifull / Ibat = motor / battery current "
          "at full-throttle launch")
    if oei_col:
        print("OEI = one-motor-out thrust / required (must be >= 1)")

    # Summary
    if recommended:
        r = recommended
        print(f"\nRecommended: {r['prop']} prop + {r['motor']} -> {r['energy']:.0f} Wh mission energy")
        print(f"  (most launch thrust within {ENERGY_TOLERANCE:.0%} of the lowest energy)")
    else:
        print("\nNo feasible configuration.")
    if unreachable:
        print("Cannot reach the required thrust: " + ", ".join(unreachable))

    # Detailed breakdown
    if SHOW_CONFIG is not None:
        explain(*SHOW_CONFIG, "CHOSEN CONFIGURATION")
    elif recommended:
        D, P = (float(x) for x in recommended["prop"].split("x"))
        explain(D, P, recommended["motor"], "RECOMMENDED CONFIGURATION")


if __name__ == "__main__":
    main()