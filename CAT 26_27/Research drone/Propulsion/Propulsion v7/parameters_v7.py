#%%
import numpy as np

"""
# ==============================================================================
# V1: AIRFRAME & PROPULSION ARCHITECTURE
# ==============================================================================
M = 4

SPAN = 2.8
A_WING = 0.56
MAC = 0.2
V_REF_OPENVSP = 53

THICKNESS_RATIO = 0.118
E_OSWALD = 0.78
# C_L_MAX = 0.9
C_L_MAX_MARGIN = 0.85
C_L_MAX = 1.2 * C_L_MAX_MARGIN

S_WET_FUSELAGE_OPENVSP = 0.28
S_WET_WING_OPENVSP = 1.07
S_WET_TAILBOOM_OPENVSP = 0.06
S_WET_TAIL_HORIZONTAL_OPENVSP = 0.18
S_WET_TAIL_VERTICAL_OPENVSP = 0.12

S_WET = S_WET_FUSELAGE_OPENVSP + S_WET_WING_OPENVSP + 2 * S_WET_TAILBOOM_OPENVSP + S_WET_TAIL_HORIZONTAL_OPENVSP + S_WET_TAIL_VERTICAL_OPENVSP

C_D_OPENVSP = 0.01942

D_OVER_Q_EXTRA = 0.0005
D_OVER_Q = A_WING * C_D_OPENVSP + D_OVER_Q_EXTRA

N_MOTORS = 1
EXTRA_CDA_PER_MOTOR = 0.0004  # Extra nacelle drag area per additional motor [m^2]
REQUIRE_ONE_MOTOR_OUT = True

# one-engine-inoperative flight
OEI_SPEED = 23              
OEI_DRAG_FACTOR = 1.15
"""
# ==============================================================================
# V2: AIRFRAME & PROPULSION ARCHITECTURE
# ==============================================================================
M = 4

SPAN = 2
A_WING = 0.44
MAC = 0.22
V_REF_OPENVSP = 53

THICKNESS_RATIO = 0.118
E_OSWALD = 0.78
C_L_MAX_MARGIN = 0.85
C_L_MAX = 1.2 * C_L_MAX_MARGIN

S_WET_FUSELAGE_OPENVSP = 0.28
S_WET_WING_OPENVSP = 0.83
S_WET_TAILBOOM_OPENVSP = 0.06
S_WET_TAIL_HORIZONTAL_OPENVSP = 0.15
S_WET_TAIL_VERTICAL_OPENVSP = 0.12

S_WET = S_WET_FUSELAGE_OPENVSP + S_WET_WING_OPENVSP + 2 * S_WET_TAILBOOM_OPENVSP + S_WET_TAIL_HORIZONTAL_OPENVSP + S_WET_TAIL_VERTICAL_OPENVSP

C_D_OPENVSP = 0.02028

D_OVER_Q_EXTRA = 0.0005
D_OVER_Q = A_WING * C_D_OPENVSP + D_OVER_Q_EXTRA

N_MOTORS = 1
EXTRA_CDA_PER_MOTOR = 0.0004  # Extra nacelle drag area per additional motor [m^2]
REQUIRE_ONE_MOTOR_OUT = True

# one-engine-inoperative flight
OEI_SPEED = 23              
OEI_DRAG_FACTOR = 1.15
# """

# ==============================================================================
# BATTERY & ELECTRONICS LIMITS
# ==============================================================================
CELLS_SERIES = 6
CELLS_PARALLEL = 2

# Amprius SA08 - see ELECTRONICS folder on Drive
CELL_ENERGY = 36.72
U_CELL_MIN = 3.2
U_CELL_SPRINT = 3.5
I_CELL_MARGIN = 0.5
I_CELL_CONTINUOUS = 54.0 * I_CELL_MARGIN
I_CELL_PULSE = 86.4 * I_CELL_MARGIN
R_BATT_WIRING_OHM = 0.02
R_BATT_CELL_OHM = 0.03 # DCIR + welds + leads [ohm]
R_BATT_OHM = R_BATT_CELL_OHM + R_BATT_WIRING_OHM
USABLE_BATT = 0.7

U_BATT_MIN = CELLS_SERIES * U_CELL_MIN
U_BATT_SPRINT = CELLS_SERIES * U_CELL_SPRINT
E_PACK = CELLS_SERIES * CELLS_PARALLEL * CELL_ENERGY

P_AVIONICS = 22
I_MAX_ESC = 100

ETA_ESC = 0.94
ETA_BEC = 0.9

# ==============================================================================
# MISSION PROFILE & SEARCH SPACE
# ==============================================================================
DIAMETERS = [14, 15, 16, 17, 18]
PITCHES = [14, 15, 16, 17, 18]

# Positive = tailwind on outbound leg, headwind on return leg [m/s]
V_WIND = -15.0
# V_WIND = 0
WIND_REVERSES_ON_RETURN = True

V_LAUNCH_EXIT = 14

MORE_DRONES = 1 / 2

SPRINT_DISTANCE = 44e3 * MORE_DRONES
SPRINT_DURATION = 20 * MORE_DRONES
LOITER_DURATION = 40 
RETURN_DISTANCE = SPRINT_DISTANCE
RETURN_DURATION = 40 * MORE_DRONES

SPRINT_GROUND_MIN = SPRINT_DISTANCE / (SPRINT_DURATION * 60)
RETURN_GROUND_MIN = RETURN_DISTANCE / (RETURN_DURATION * 60)

LOITER_TURN_RADIUS = 100
LOITER_WIND_OVERHEAD = 0.15

PHASES = [
    dict(name="sprint", V=None, distance=SPRINT_DISTANCE, leg="out", min_ground=SPRINT_GROUND_MIN),
    dict(name="loiter", V=21, duration=LOITER_DURATION * 60, turn_radius=LOITER_TURN_RADIUS),
    dict(name="return", V=None, distance=RETURN_DISTANCE, leg="home", min_ground=RETURN_GROUND_MIN),
    dict(name="climb",  V=18, climb=15, duration=30),
]

# ==============================================================================
# BEM PROPELLER CALIBRATION & OPTIMIZER SETTINGS
# ==============================================================================
# radians
LIFT_SLOPE = 5.7
ALPHA_STALL = np.deg2rad(11)

# Blade zero-lift drag coefficient [-], quadratic lift-induced drag factor [-]
C_D_0 = 0.007384
C_D_2 = 0.06641

# Reference Reynolds number & exponent [-]
RE_REF = 1.4e5
RE_EXP = -0.5

# Empirical blade chord multiplier (UIUC fit) [-]
CHORD_SCALE = 1.133

# Blade zero-lift angle of attack [rad]
ALPHA_0 = -0.01972

SHOW_CONFIG = None

# Required full-throttle / climb thrust ratio for rail launch
T_LAUNCH_MARGIN = 1.3

# CHANGED: 20-min continuous limit inside fuselage (0.70 risks overheating)
I_CONT_FRACTION = 0.6

# [m/s]
V_OPT_STEP = 1 
V_OPT_MAX = 55

THR_MAX_CRUISE = 0.9
THR_MAX_CLIMB = 0.8

# Energy band (+2%) within which highest launch margin wins
E_TOLERANCE = 0.02

ROWS_TO_SHOW = 10
LAUNCH_PHASE = "climb"

# ==============================================================================
# MOTOR DATABASE
# Format: "Name": (Kv [rpm/V], R_ohm [ohm], I_0 [A], I_burst_max [A], max_cells_S)
# ==============================================================================
MOTORS = {
    # "AT2820 880":  (880,  0.039,  1.6,  45, 4),
    # "AT2820 1050": (1050, 0.028,  2.0,  65, 4),
    # "AT2820 1250": (1250, 0.016,  2.7,  70, 4),
    # "AT2814 900":  (900,  0.082,  1.2,  45, None),
    # "AT2814 1050": (1050, 0.035,  1.5,  50, None),
    # "AT2814 1200": (1200, 0.026,  1.8,  55, None),
    # "SW2814 1000": (1000, 0.029,  2.0,  55, 4),
    # "SW2814 1250": (1250, 0.0197, 2.98, 75, 4),
    "AT3520 550":  (550,  0.031,  1.1,  50, 6),
    # "AT3520 720":  (720,  0.020,  1.6,  70, 5),
    # "AT3520 850":  (850,  0.014,  2.0,  70, 4),
    "X3520 520":   (520,  0.030,  1.1,  70, 6),
    # "X3520 720":   (720,  0.019,  1.4,  72, 5),
    # "X3520 880":   (880,  0.015,  2.0,  84, 4),
    "AT3530 580":  (580,  0.018,  1.9,  65, 6),
    "X3525 650":   (650,  0.0152, 1.6,  90, 6),
    "AT4120 500":  (500,  0.021,  1.4,  65, 6),
    "AT4120 560":  (560,  0.017,  1.6,  70, 6),
    # "AT4125 450":  (450,  0.023,  1.3,  65, 6),
    # "AT4125 540":  (540,  0.016,  1.7,  75, 6),
    # "AT4130 380":  (380,  0.026,  1.2,  70, 8),
    # "AT4130 450":  (450,  0.019,  1.5,  80, 6),
    "X4120 465":   (465,  0.024,  1.3,  60, 6),
    # "X4130 380":   (380,  0.025,  1.2,  75, 8),
    "Scorpion SII-4025-520KV": (520, 0.016, 1.4, 100, 6),
    "SunnySky X4130-III 520KV": (520, 0.0129, 2.5, 120, 6),
    "Scorpion SII-4020-540KV": (540, 0.020, 1.22, 85, 6),
    "T-Motor AT4125 540": (540, 0.014, 2.6, 85, 6),
    "T-Motor AT4130 450": (450, 0.0168, 2.5, 75, 6),
    "X4130 380":      (380, 0.0209, 1.47, 75,  6)
}