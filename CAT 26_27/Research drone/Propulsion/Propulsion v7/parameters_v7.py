#%%
import numpy as np

# ==============================================================================
# 1. AIRFRAME & PROPULSION ARCHITECTURE
# ==============================================================================
SPAN = 2.8                    # Wingspan [m]
A_WING = 0.56                 # CHANGED: 2.8 * 0.20 m constant chord [m^2] (use 0.44 only if truly tapered)
MAC = 0.20                    # Mean aerodynamic chord [m]
THICKNESS_RATIO = 0.10        # Airfoil max thickness-to-chord ratio [-] (bump to 0.12 if thickened for spar)
E_OSWALD = 0.78               # CHANGED: slightly more conservative w/ fuselage/boom interference [-]
C_L_MAX = 0.9                 # Max lift coefficient (thin high-speed airfoil, no flaps) [-]

# Wetted area for unmodified drag_area(v) [m^2]:
#   ~1.08 m^2 exposed wing (0.53 m^2 x 2.04) + ~0.34 m^2 tail/boom + ~0.33 m^2 fuselage/nose dome
#   (Use ~1.55 m^2 if A_WING is genuinely 0.44 m^2 tapered.)
S_WET = 1.75                  # CHANGED: full aircraft wetted area, not wing alone [m^2]
DRAG_MISC = 1.18              # CHANGED: dome seam, cooling ducts (ESC/motor/Pi), linkages, antennas, junctions [-]
M = 4.5                       # CHANGED: realistic baseline MTOW w/ 24x 21700 + ZR10 + dome + D-box [kg]

N_MOTORS = 1                  # Number of propulsion units (1 = single, 2 = twin)
EXTRA_CDA_PER_MOTOR = 0.0004  # Extra nacelle drag area per additional motor [m^2]
REQUIRE_ONE_MOTOR_OUT = True  # Enforce safe OEI level flight when N_MOTORS > 1
OEI_SPEED = 23.0              # Target airspeed during one-engine-inoperative flight [m/s]
OEI_DRAG_FACTOR = 1.15        # Asymmetric yaw/rudder trim drag penalty in OEI [-]

# ==============================================================================
# 2. BATTERY & ELECTRONICS LIMITS
# ==============================================================================
# 6S4P (24x 21700 cells, ~1.7 kg bare cells) matches the original 432 Wh nominal pack energy.
# For -15 m/s headwind sprints, consider testing 8S4P (32 cells) + 380-450 KV motors (higher M!).
CELLS_SERIES = 8              # Battery series cell count (S)
CELLS_PARALLEL = 2            # CHANGED: 4P needed for ~432 Wh with real 21700 cells

CELL_ENERGY = 36.04           # CHANGED: real ~5000 mAh / 3.6 V 21700 cell [Wh]
                              # (Revert to 36.04 only if using 10 Ah pouch/large-format cells or 2P modules.)
U_CELL_MIN = 3.2              # End-of-discharge loaded cell voltage [V]
U_CELL_MAX = 4.15             # Full-charge loaded cell voltage [V]
I_CELL_CONT = 20.0            # ADDED: safe 20-min continuous discharge per cell inside enclosed pod [A]
I_CELL_PULSE = 30.0           # Max short-duration pulse discharge per cell (launch/climb) [A]
R_BATT_OHM = 0.04             # ADDED (for future sag calc in prop_sizing): ~pack DCIR + welds + leads [ohm]
USABLE_BATT = 0.80            # Usable fraction of nominal pack capacity [-]

U_BATT_MIN = CELLS_SERIES * U_CELL_MIN              # Worst-case loaded pack voltage [V]
U_BATT_MAX = CELLS_SERIES * U_CELL_MAX              # Fresh loaded pack voltage [V]
E_PACK = CELLS_SERIES * CELLS_PARALLEL * CELL_ENERGY  # Total nominal energy [Wh]
I_LIM_BATT = I_CELL_CONT * CELLS_PARALLEL           # CHANGED: limit sprint/cruise using continuous rating [A]

P_AVIONICS = 22               # CHANGED: ZR10 (4 W avg / 12 W peak) + Pi 5 + Pixhawk 6X + radios/servos [W]
I_MAX_ESC = 120               # Continuous current rating per ESC [A] (requires ducted airflow!)
ETA_ESC = 0.94                # CHANGED: slightly more conservative across sprint + part-throttle loiter [-]

# ==============================================================================
# 3. SSRS MISSION PROFILE & SEARCH SPACE
# ==============================================================================
DIAMETERS = [14, 15, 16, 17, 18, 19, 20]  # Candidate prop diameters [in] (check gear/belly clearance >16 in)
PITCHES = [13, 14, 15, 16, 17, 18]        # Candidate prop pitches [in] (verify COTS availability for P/D > 1)

# Positive V_WIND = tailwind on outbound leg, headwind on return leg [m/s]
# CHANGED: set to -15.0 when sizing prop/motor for worst-case headwind (0.0 hides headwind failures!)
V_WIND = -15.0

SPRINT_DISTANCE = 44e3 / 2
SPRINT_DURATION = 12
LOITER_DURATION = 40 
RETURN_DISTANCE = SPRINT_DISTANCE
RETURN_DURATION = 20

# Outbound 44 km in 19.5 min = 37.6 m/s ground speed (requires ~53 m/s TAS in -15 m/s headwind).
# If your target is strictly 35 m/s ground speed (21 min for 44 km), replace with 35.0 to save ~18% sprint power.
SPRINT_GROUND_MIN = SPRINT_DISTANCE / (SPRINT_DURATION * 60)
RETURN_GROUND_MIN = RETURN_DISTANCE / (RETURN_DURATION * 60)     # ADDED: enforces ~40 min return cruise (~18.3 m/s ground speed)
LOITER_TURN_RADIUS = 100                  # Orbit radius around rescue target [m]

PHASES = [
    dict(name="sprint", V=None, distance=SPRINT_DISTANCE, leg="out", min_ground=SPRINT_GROUND_MIN),
    dict(name="loiter", V=21, duration=LOITER_DURATION * 60, turn_radius=LOITER_TURN_RADIUS),
    dict(name="return", V=None, distance=RETURN_DISTANCE, leg="home", min_ground=RETURN_GROUND_MIN),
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

SHOW_CONFIG = None            # e.g. (15, 14, "X3525 650")

T_LAUNCH_MARGIN = 1.3         # Required full-throttle / climb thrust ratio for rail launch
I_CONT_FRACTION = 0.60        # CHANGED: 20-min continuous limit inside fuselage (0.70 risks overheating)
V_OPT_STEP = 1                # Step size [m/s] when optimizing phase airspeed (V=None)
V_OPT_MAX = 58                # Upper airspeed bound [m/s] (~53 m/s needed in -15 m/s headwind)
THR_MAX_CRUISE = 0.85         # Max allowed throttle in cruise/loiter [-]
THR_MAX_CLIMB = 0.80          # Max allowed throttle in climb/launch [-]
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

# CHANGED: disabled by default so optimizer only recommends real COTS motors
# INCLUDE_SYNTH_MOTORS = False
# if INCLUDE_SYNTH_MOTORS:
#     for kv in range(350, 951, 50):
#         MOTORS[f"SYNTH_{kv}KV"] = (kv, 0.020, 1.5, 75, 6)

INCLUDE_SYNTH_MOTORS = True
if INCLUDE_SYNTH_MOTORS:
    for kv in range(380, 621, 20):
        # I_burst_max = 135 A gives 81 A continuous at I_CONT_FRACTION = 0.60
        MOTORS[f"SYNTH_{kv}KV"] = (kv, 0.020, 1.8, 135, CELLS_SERIES)
        
ETA_BEC = 0.90                # Avionics DC-DC / BEC efficiency [-]
V_LAUNCH_EXIT = 14.0          # Rail-launch exit speed [m/s] (None = auto 1.1 * v_stall)