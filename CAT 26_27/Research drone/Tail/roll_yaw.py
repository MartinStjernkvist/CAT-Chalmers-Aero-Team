#%%
import numpy as np

# =============================================================== INPUT ======
# --- Geometry: wing (same values as trim_v3.py) ---
Sw = 0.420                        # wing area [m^2]
AR = 6                            # wing aspect ratio
MAC = 0.323                       # mean aerodynamic chord [m]
MGC = 0.311                       # mean geometric chord [m]
Xcg = 0.38                        # CG, fraction of MGC from the wing leading edge
Xacw = 0.25                       # wing aerodynamic centre, fraction of MAC
lamba = 0                         # sweep used in the sidewash factor [rad]
dihedral = 0                      # [deg]

# --- Geometry: vertical tail ---
Sv = 0.026                        # Verticl tail area [m^2]
MAC_VT = 0.097                     # Vertical tail chord [m]
MGC_VT = 0.101 
x_VT_LE = 1.0                     # Vertical tail leading edge, from the wing leading edge [m]
Zv_over_bv = 0.4                  # V-tail AC height above the CG, as fraction of its span
                                  # ASSUMPTION: CG on the fuselage axis. Update when known.
k_v = 1.0                         # effective-AR factor (end plate / fuselage effect)
Svs = Sv
Zwf = 0                           # wing-fuselage height (no fuselage -> 0)
Df = 1.0                          # fuselage diameter (unused while Zwf = 0)

# --- Flight conditions (wing CL from Flow 5) ---
CL_cruise = 0.2689434
CL_stall = 0.8850614

# --- Wing roll term ---
ClBetaw_per_CL = -0.1             

# Old
CFBetav_cfd = -3.1903e-3 * 180/np.pi   # per rad, referenced to Sw
ClBetav_cfd = -0.8665                  # per rad, source/normalisation unknown

# --- Propeller / fuselage (later) ---
# FpBeta = 100
# v=25
# v_rel = v*np.cos(beta)
# Ap = 0.0613
# FpBeta = 0.5*rho*(v_rel**2)*Ap*C
# q = rho*(v**2)/2
# DBetapDbeta =


# =========================================================== FUNCTIONS ======
def lift_slope(AR_eff, eta=1.0, sweep=0.0, M=0.0):
    """Lift-curve slope [per rad]. Helmbold / DATCOM (Raymer eq. 12.6)."""
    return 2*np.pi*AR_eff / (
        2 + np.sqrt(4 + AR_eff**2 * (1 + np.tan(sweep)**2 - M**2) / eta**2)
    )


def sidewash_factor():
    """eta_v * (1 + d_sigma/d_beta): V-tail sidewash and dynamic pressure."""
    return (
        0.724
        + (3.06*Svs/Sw)/(1+np.cos(lamba))
        # - 0.4*Zwf/Df
        + 0.009*AR
    )


def CnBeta_wing(CL):
    return (CL**2)*(1/(4*np.pi*AR))              # unswept wing


def ClBeta_wing(CL):
    ClBetaw_dihedral = 0.0002*dihedral           # per deg of dihedral? check source
    return ClBetaw_dihedral + ClBetaw_per_CL*CL


# ============================================================ DERIVED =======
b = np.sqrt(AR*Sw)                               # wing span [m]

AR_v = Sv / MAC_VT**2                            #aspect ratio
b_v = np.sqrt(AR_v*Sv)                           # span [m]
CLalpha_v = lift_slope(k_v*AR_v)                 # slope [per rad]

x_cg = Xcg*MGC                                   # CG from the wing LE [m]
x_acv = x_VT_LE + 0.25*MAC_VT                    # V-tail AC from the wing LE [m]
lv = x_acv - x_cg                                # moment arm [m]
zv = Zv_over_bv * b_v                            # AC height above CG [m]
Vv = Sv*lv/(Sw*b)                                # volume coefficient

# V-tail side-force slope [per rad, referenced to Sw]; negative = restoring
CFBetav = -CLalpha_v * sidewash_factor() * (Sv/Sw)

CnBetav = -CFBetav * (lv/b)                      # > 0 stabilising
ClBetav = CFBetav * (zv/b)                       # < 0 stabilising if tail above CG


# ============================================================== RESULTS =====
print("=== V-tail model ===")
print("b:", b, " lv:", lv, " lv/b:", lv/b, " V_v:", Vv)
print("AR_v:", AR_v, " CLalpha_v [per deg]:", CLalpha_v*np.pi/180)
print("sidewash factor:", sidewash_factor())
print("CFBetav model:", CFBetav, " CFD:", CFBetav_cfd)
print("CnBetav:", CnBetav)
print("ClBetav model:", ClBetav, " CFD:", ClBetav_cfd)

for name, CL in (("Cruise", CL_cruise), ("Stall", CL_stall)):
    CnBeta = (
        CnBeta_wing(CL)
        # + CnBetafus
        + CnBetav
        # - FpBeta / (q*Sw) * DBetapDbeta * (Xcg - Xp)  # propeller, later
    )
    ClBeta = (
        ClBeta_wing(CL)
        + ClBetav
    )
    print(f"\n=== {name} (CL = {CL:.3f}) ===")
    print("CnBeta (want > 0):", CnBeta)
    print("ClBeta (want < 0):", ClBeta)
