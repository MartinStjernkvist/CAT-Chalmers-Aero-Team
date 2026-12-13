#%%
import numpy as np

# ==============================================================================
# 1. AIRFRAME & PROPULSION ARCHITECTURE
# ==============================================================================
SPAN = 2.8                    # Wingspan [m]
A_WING = 0.44                 # Projected wing reference area [m^2]
MAC = 0.2                     # Mean aerodynamic chord [m]
THICKNESS_RATIO = 0.1         # Airfoil max thickness-to-chord ratio [-]
E_OSWALD = 0.8                # Oswald span efficiency factor [-]
C_L_MAX = 0.9                 # Max lift coefficient (used for stall check) [-]
S_WET = 0.9                   # Total aircraft wetted area [m^2]
DRAG_MISC = 1.1               # Parasitic drag multiplier for interference/antennas [-]
M = 4.0                       # Aircraft takeoff mass [kg] (verify 4.0-4.5 kg w/ payload)

N_MOTORS = 1                  # Number of propulsion units (1 = single, 2 = twin)
EXTRA_CDA_PER_MOTOR = 0.0004  # Extra nacelle drag area per additional motor [m^2]
REQUIRE_ONE_MOTOR_OUT = True  # Enforce safe OEI level flight when N_MOTORS > 1
OEI_SPEED = 23.0              # Target airspeed during one-engine-inoperative flight [m/s]
OEI_DRAG_FACTOR = 1.15        # Asymmetric yaw/rudder trim drag penalty in OEI [-]

# ==============================================================================
# 2. BATTERY & ELECTRONICS LIMITS
# ==============================================================================
# 6S2P (12x 21700 cells): matches 500-720 KV motors & cuts I^2*R losses vs 4S3P
CELLS_SERIES = 6              # Battery series cell count (S)
CELLS_PARALLEL = 2            # Battery parallel cell count (P)
# CELLS_SERIES = 4            # Alternative 4S3P pack (same 12 cells, lower voltage)
# CELLS_PARALLEL = 3

CELL_ENERGY = 36.04           # Nominal energy per cell [Wh]
U_CELL_MIN = 3.2              # End-of-discharge loaded cell voltage [V]
U_CELL_MAX = 4.15             # Full-charge loaded cell voltage [V]
I_CELL_PULSE = 30.0           # Max allowable discharge current per cell [A]
USABLE_BATT = 0.80            # Usable fraction of nominal pack capacity [-]

U_BATT_MIN = CELLS_SERIES * U_CELL_MIN              # Worst-case loaded pack voltage [V]
U_BATT_MAX = CELLS_SERIES * U_CELL_MAX              # Fresh loaded pack voltage [V]
E_PACK = CELLS_SERIES * CELLS_PARALLEL * CELL_ENERGY  # Total nominal energy [Wh]
I_LIM_BATT = I_CELL_PULSE * CELLS_PARALLEL          # Max pack discharge current [A]

P_AVIONICS = 15               # Constant avionics power (Pixhawk 6X, Pi 5, SIYI ZR10) [W]
I_MAX_ESC = 80                # Continuous current rating per ESC [A]
ETA_ESC = 0.95                # ESC electrical efficiency [-]

# ==============================================================================
# 3. SSRS MISSION PROFILE & SEARCH SPACE
# ==============================================================================
DIAMETERS = [14, 15, 16, 17, 18, 19, 20]  # Candidate prop diameters [in]
PITCHES = [13, 14, 15, 16, 17, 18]    # Candidate prop pitches [in]

# Positive V_WIND = tailwind on outbound leg, headwind on return leg [m/s]
V_WIND = 0.0

# Ensure outbound 44 km transit stays under 19.5 min even into a headwind
SPRINT_GROUND_MIN = 44e3 / (19.5 * 60)  # ~37.6 m/s minimum groundspeed
LOITER_TURN_RADIUS = 100                # Orbit radius around rescue target [m]

PHASES = [
    dict(name="sprint", V=None, distance=44e3, leg="out", min_ground=SPRINT_GROUND_MIN),
    dict(name="loiter", V=21, duration=40 * 60, turn_radius=LOITER_TURN_RADIUS),
    dict(name="return", V=None, distance=44e3, leg="home"),
    dict(name="climb",  V=18, climb=15, duration=30),
]

# ==============================================================================
# 4. BEM PROPELLER CALIBRATION & OPTIMIZER SETTINGS
# ==============================================================================
LIFT_SLOPE = 5.7              # Blade airfoil lift-curve slope [1/rad]
ALPHA_STALL = np.deg2rad(11)  # Blade section stall angle of attack [rad]
C_D_0 = 0.007384              # Blade zero-lift drag coefficient [-]
C_D_2 = 0.06641               # Blade quadratic lift-induced drag factor [-]
RE_REF = 1.4e5                # Reference Reynolds number for drag scaling [-]
RE_EXP = -0.5                 # Reynolds number drag exponent [-]
CHORD_SCALE = 1.133           # Empirical blade chord multiplier (UIUC fit) [-]
ALPHA_0 = -0.01972            # Blade zero-lift angle of attack [rad]

# Single source of truth for manual inspection across all scripts (or None for auto)
SHOW_CONFIG = None            # e.g. (15, 14, "X3525 650")

T_LAUNCH_MARGIN = 1.3         # Required full-throttle / climb thrust ratio for rail launch
I_CONT_FRACTION = 0.7         # Continuous thermal current limit as share of motor burst max
V_OPT_STEP = 1                # Step size [m/s] when optimizing phase airspeed (V=None)
V_OPT_MAX = 58                # Upper airspeed bound [m/s] (~53 m/s needed in -15 m/s headwind)
THR_MAX_CRUISE = 0.85         # Max allowed throttle in cruise/loiter [-]
THR_MAX_CLIMB = 0.8           # Max allowed throttle in climb/launch [-]
E_TOLERANCE = 0.02            # Energy band (+2%) within which highest launch margin wins
ROWS_TO_SHOW = 25             # Number of ranked configurations printed in summary table
LAUNCH_PHASE = "climb"        # Phase name used to evaluate launch thrust margin

# ==============================================================================
# 5. MOTOR DATABASE
# Format: "Name": (Kv [rpm/V], R_ohm [ohm], I_0 [A], I_burst_max [A], max_cells_S)
# ==============================================================================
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
    "X4130 380":   (380,  0.025,  1.2,  75, 8),
}

# Temporary parametric sweep to identify optimal Kv before picking COTS datasheets
for kv in range(350, 951, 50):
    MOTORS[f"SYNTH_{kv}KV"] = (kv, 0.020, 1.5, 75, 6)