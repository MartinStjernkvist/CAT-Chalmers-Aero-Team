#%%
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Variables
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

# --- Wing ---
SPAN = 2.8              # wingspan [m]
WING_AREA = 0.44        # projected wing area [m2]
MAC = 0.2               # mean aerodynamic chord [m]
THICKNESS_RATIO = 0.1   # max thickness / chord
OSWALD = 0.80           # Oswald span efficiency
CL_MAX = 0.9            # max lift coefficient (stall warning only)
S_WET = 0.9             # wetted area [m2]
DRAG_MISC = 1.1         # +10% for interference, motor, antennas, gaps

# --- Propulsion layout ---
N_MOTORS = 1
EXTRA_CDA_PER_MOTOR = 0.0004  # drag area per extra motor nacelle/mount [m2]
REQUIRE_ONE_MOTOR_OUT = True  # when N_MOTORS > 1, require safe flight on one motor
OEI_SPEED = 23.0              # airspeed to hold on one motor [m/s]
OEI_DRAG_FACTOR = 1.15        # +15% yaw-trim drag penalty in OEI

# --- Battery ---
CELLS_SERIES = 4        # S: cells in series
CELLS_PARALLEL = 3      # P: cells in parallel
# CELLS_SERIES = 6        # S: cells in series
# CELLS_PARALLEL = 2      # P: cells in parallel

CELL_ENERGY = 36.04     # energy per cell [Wh]
V_CELL_MIN = 3.2        # loaded cell voltage late in flight [V]
V_CELL_MAX = 4.15       # loaded cell voltage on a fresh pack at launch [V]
V_CELL_MIN = 3.2        # loaded cell voltage late in flight [V]
CELL_PULSE_CURRENT = 30 # max current per cell for <= 30 s [A]
USABLE_FRACTION = 0.8   # usable share of pack energy

V_BATT_MIN = CELLS_SERIES * V_CELL_MIN
V_BATT_MAX = CELLS_SERIES * V_CELL_MAX
PACK_ENERGY = CELLS_SERIES * CELLS_PARALLEL * CELL_ENERGY
I_LIM_BATTERY = CELL_PULSE_CURRENT * CELLS_PARALLEL

# --- Electronics ---
P_AVIONICS = 15         # avionics payload power [W]
ESC_MAX_CURRENT = 80    # current rating per ESC [A]

# --- Propellers to test [inch] ---
DIAMETERS = [12, 13, 14, 15, 16, 17, 18, 19, 20]
PITCHES = [10, 11, 12, 13, 14, 15, 16, 17, 18]

# --- Mission ---
# Positive WIND = tailwind out, headwind home.
WIND = 0

PHASES = [
    dict(name="sprint", V=35.0, distance=44e3, leg="out"),
    dict(name="loiter", V=17.0, duration=40 * 60),
    dict(name="return", V=None, distance=44e3, leg="home"),  # V=None -> auto-pick min-energy airspeed
    dict(name="climb",  V=18.0, climb=15.0, duration=30),
]

# --- Propeller BEM calibration (fitted to UIUC wind-tunnel data) ---
LIFT_SLOPE = 5.7
ALPHA_STALL = np.deg2rad(11)
CD_0, CD_2 = 0.007384, 0.06641
RE_REF, RE_EXP = 1.4e5, -0.5
CHORD_SCALE = 1.133
ALPHA_0 = -0.01972

SHOW_CONFIG = None      # e.g. (11, 9, "X3520 880"), or None for recommended

# --- Feasibility & ranking ---
LAUNCH_THRUST_MARGIN = 1.0

# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Constants or not that adjustable
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

INCH = 0.0254       # m
MU_AIR = 1.81e-5    # dynamic viscosity of air [Pa s]
G = 9.81                # gravity [m/s2]
RHO = 1.225             # air density [kg/m3]

MASS = 4                # takeoff mass [kg]

# --- Electronics ---
ETA_ESC = 0.95          # ESC efficiency

# --- Motors: name: (Kv [rpm/V], resistance [ohm], no-load current [A], max current [A], max cells S) ---
MOTORS = {
    "AT2820 880":  (880,  0.039,  1.6,  45, 4),
    "AT2820 1050": (1050, 0.028,  2.0,  65, 4),
    "AT2820 1250": (1250, 0.016,  2.7,  70, 4),
    "AT2814 900":  (900,  0.082,  1.2,  45, None),
    "AT2814 1050": (1050, 0.035,  1.5,  50, None),
    "AT2814 1200": (1200, 0.026,  1.8,  55, None),
    "SW2814 1000": (1000, 0.029,  2.0,  55, 4),
    "SW2814 1250": (1250, 0.0197, 2.98, 75, 4),
    "AT3520 550":  (550,  0.031,  1.1,  50, 6),
    "AT3520 720":  (720,  0.020,  1.6,  70, 5),
    "AT3520 850":  (850,  0.014,  2.0,  70, 4),
    "X3520 520":   (520,  0.030,  1.1,  70, 6),
    "X3520 720":   (720,  0.019,  1.4,  72, 5),
    "X3520 880":   (880,  0.015,  2.0,  84, 4),
    "AT3530 580":  (580,  0.018,  1.9,  65, 6),
    "X3525 650":   (650,  0.0152, 1.6,  90, 6),
    "AT4120 500":  (500,  0.021,  1.4,  65, 6),
    "AT4120 560":  (560,  0.017,  1.6,  70, 6),
    "AT4125 450":  (450,  0.023,  1.3,  65, 6),
    "AT4125 540":  (540,  0.016,  1.7,  75, 6),
    "AT4130 380":  (380,  0.026,  1.2,  70, 8),
    "AT4130 450":  (450,  0.019,  1.5,  80, 6),
    "X4120 465":   (465,  0.024,  1.3,  60, 6),
    "X4130 380":   (380,  0.025,  1.2,  75, 8)
}

# --- Feasibility & ranking ---
THROTTLE_MAX_CRUISE = 0.85
V_OPT_STEP = 1.0            # airspeed search step [m/s] when a phase has V=None
V_OPT_MAX = 40.0            # max airspeed considered when optimizing phase V [m/s]
THROTTLE_MAX_CLIMB = 0.80
ENERGY_TOLERANCE = 0.02
ROWS_TO_SHOW = 25
LAUNCH_PHASE = "climb"
