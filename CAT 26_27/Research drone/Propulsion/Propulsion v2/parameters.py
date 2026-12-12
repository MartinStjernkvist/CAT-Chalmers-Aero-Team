import numpy as np
import matplotlib.pyplot as plt

import prop_sizing_v2 as ps

INCH = 0.0254       # m
MU_AIR = 1.81e-5    # dynamic viscosity of air [Pa s]

# =====================================================================================
# INPUTS
# =====================================================================================

# --- Aircraft ---
MASS = 4              # takeoff mass [kg]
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
N_MOTORS = 1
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


WIND = 15                   # wind speed [m/s]
TWIN_EXTRA_MASS = 0.2       # extra mass of the second motor, ESC and wiring [kg] (added for the twin only)
FONT_SIZE = 16              # base font size of the figure

# Prop + motor to use for each motor count: (diameter [in], pitch [in], motor name from MOTORS in prop_sizing.py).
# None = use the recommended configuration from prop_sizing.py (slower, runs the full sizing first).
CONFIGS = {
    1: (11, 10, "X3520 880"),
    2: (10, 10, "AT2814 900"),     
}

plt.rcParams.update({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE + 1, "axes.labelsize": FONT_SIZE + 1,
                     "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 3})

DISTANCE = next(p["distance"] for p in ps.PHASES if p.get("leg") == "out")      # for the title
T_LOITER = next(p["duration"] for p in ps.PHASES if p["name"] == "loiter")
SIZING_WIND = ps.WIND       # wind prop_sizing.py sizes for (used when CONFIGS picks None)

CASES = {   # name: wind as in prop_sizing.py (positive = tailwind out, headwind home)
    "Calm air\n(best case)":            0,
    "Headwind home\n(worst case)":      WIND,
}