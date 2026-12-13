#%%
# Longitudinal trim and static stability

import numpy as np

# =============================================================== INPUT ======
# --- Geometry: wing ---
Sw = 0.420                        # wing area [m^2]
MAC = 0.323                       # mean aerodynamic chord [m]
MGC = 0.311                       # mean geometric chord [m], reference length
AR = 6                            # wing aspect ratio

# --- Geometry: H-tail ---
# Sh = 0.052
# Sh = 0.083
# Sh = 0.019
# Sh = 0.012
# Sh = 0.09
Sh = 0.052                        # H-tail area [m^2]
MAC_HT = 0.13                     # H-tail chord [m] (rectangular planform assumed)
AR_h = 3.077            # H-tail aspect ratio
L_HT = 1 - 0.25*MAC + MAC_HT*0.25 # wing AC -> tail AC [m]

# --- Control surface: elevons (wing) ---
Kf = 0.85 # raymer page 436, deltaf=20
Cltheta = 3.8 # per rad # page 421 raymer
Sf = 0.042 # aileron_v2.py
CLtheta = 0.9*Kf*Cltheta*Sf/Sw #
MAC_f = 0.069 # aileron_v2.py
Xcp = (0.3-0.44*MAC_f)/MGC # raymer page 423

# --- Control surface: H-tail elevator ---
Sf_h = Sh*1*0.35
Cltheta_h = 4.45 # per rad # page 421 raymer
Kf_h = 0.79 # raymer page 436, deltaf=20
CLtheta_h = 0.9*Kf_h*Cltheta_h*Sf_h/Sw
MAC_f_h = 0.3*MAC_HT              # elevator chord = 30 % of tail chord
# Xcp_h = (1+0.13-0.425*MAC_f_h)/MGC # raymer page 423
Xcp_h = (1+MAC_HT-0.425*MAC_f_h)/MGC # raymer page 423

# --- Aerodynamics ---
eta_h = 0.9                       # page 412 raymer
incidence_h = -1.6                  # H-tail incidence [deg]
CLalpha = 0.06*180/np.pi          # wing, per rad (Flow 5)
# CLalphah = 0.059*180/np.pi      # H-tail, per rad (Flow 5)
eta_airfoil_h = 1.0               # H-tail airfoil lift slope / 2pi
sweep_h = 0.0                     # H-tail quarter-chord sweep [rad]
alpha0_h = 0.0                    # H-tail zero-lift angle [deg], symmetric tail

# --- Flow 5 results: cruise ---
alpha_w_cruise = 1.5              # wing AoA [deg]
Cm_airfoil_cruise = -0.079        # 1.5 AoA
CL_cruise = 0.2689434             # 1.5 AoA
# CLh_cruise = -0.1190424         # -2 AoA
# CLh_cruise = 0.0595414 # 1 AoA
CLh_cruise_cfd = -0.0595497 # -1AoA  (only used to validate the model)

# --- Flow 5 results: stall ---
alpha_w_stall = 12                # wing AoA [deg]
V_stall = 12.05                   # [m/s]
Cm_airfoil_stall = -0.01393       # 12 AoA
CL_stall = 0.8850614              # 12 AoA
# CLh_stall = 0.3260838            # 5.5 AoA
# CLh_stall =  0.5008386 # 8.5 AoA (0 indicens)
CLh_stall_cfd = 0.3846905 # 6.5AoA  (only used to validate the model)

# --- Analysis settings ---
STATIC_MARGIN_DESIGN = 0.10       # Xcg_design = Xnp - this
XCG_AFT_STALL_POINT = 0.25        # second CG used to interpolate the fwd limit
MAX_ELEVATOR_UP_STALL = 15        # max elevator deflection assumed at stall [deg]
USE_ELEVONS_AT_STALL = False      # False: only the H-tail elevator trims


# =========================================================== FUNCTIONS ======
def tail_lift_slope(AR_h, eta=1.0, sweep=0.0, M=0.0):
    """H-tail lift-curve slope [per rad]. Helmbold / DATCOM (Raymer eq. 12.6)."""
    return 2*np.pi*AR_h / (
        2 + np.sqrt(4 + AR_h**2 * (1 + np.tan(sweep)**2 - M**2) / eta**2)
    )


def downwash_deg(CL_w):
    """Downwash at the tail [deg]. Proportional to the wing LIFT, not to alpha_w,
    so the wing zero-lift angle is included automatically."""
    # epsilon = np.rad2deg(deps_dalpha * np.deg2rad(alpha_w))   # old, ~alpha_w
    return np.rad2deg(deps_dalpha * CL_w / CLalpha)


def downwash_and_tail_aoa(alpha_w, CL_w):
    """Returns (epsilon, alpha_h) in deg."""
    epsilon = downwash_deg(CL_w)
    alpha_h = alpha_w + incidence_h - epsilon
    return epsilon, alpha_h


def tail_CLh(alpha_h):
    """H-tail lift coefficient (elevator undeflected). The elevator is added
    separately through Cmwf, so it is NOT included here."""
    return CLalphah * np.deg2rad(alpha_h - alpha0_h)


def Cm_cg(CL, CLh, Xcg, Cmw, Cmwf_e, deltaf):
    """Pitching moment about the CG (unused below, kept for reference)."""
    return (
        CL * (Xcg - Xacw)
        + Cmw
        + Cmwf_e * deltaf
        # + Cmwf_h * deltaf
        # + Cmfus
        - k * CLh * (Xach - Xcg)                   # H-tail
        # - T/(q * Sw) * Zt
        # + Fp / (q * Sw) * (Xcg - Xp)
    )


def Xcg_trim(CL, CLh, Cmw):
    """CG where Cm_cg = 0 for the given CL and CLh (unused below)."""
    return (CL*Xacw - Cmw + k*CLh*Xach) / (CL + k*CLh)


def neutral_point():
    """Returns (Xnp, CLalpha_total)."""
    CLalpha_total = CLalpha + k * CLalphah * dalphahdalpha
    Xnp = (
        CLalpha * Xacw
        # - Cmalphafus
        + k * CLalphah * dalphahdalpha * Xach
        # + Fpalpha/(q*Sw) * dalphapdalpha * Xp
    ) / CLalpha_total
    # + Fpalpha/(q*Sw)
    return Xnp, CLalpha_total


def Cmwf(Kf, CLtheta, Xcp, Xcg):
    """Control-surface moment per radian of deflection (positive = up)."""
    Cmwf = Kf*CLtheta*(Xcp-Xcg)
    return Cmwf


def trim_delta(CL, CLh, Xcg, Cmw, Cm_delta_e, Cm_delta_h):
    """Deflection [rad] that gives Cm_cg = 0.
    Cm_delta_e: elevon moment per rad, Cm_delta_h: H-tail elevator per rad."""
    Cm0 = (
        CL * (Xcg - Xacw)
        + Cmw
        - k * CLh * (Xach - Xcg)
    )
    Cm_delta_total = Cm_delta_e + Cm_delta_h
    return -Cm0 / Cm_delta_total


def Xcg_fwd_exact(CL, CLh, Cmw, delta):
    """Closed-form forward CG for a given deflection [rad], H-tail elevator only.
    Cm0(x) and Cm_delta(x) are both linear in x, so Cm0 + Cm_delta*delta = 0
    can be solved directly. Used as a check on the interpolation below."""
    c = Kf_h * CLtheta_h
    return (
        (CL*Xacw - Cmw + k*CLh*Xach - c*Xcp_h*delta)
        / (CL + k*CLh - c*delta)
    )


# ============================================================ DERIVED =======
# Fractions of MGC
Xacw = 0.25*MAC/MGC               # wing aerodynamic centre
Xach = Xacw + L_HT/MGC            # H-tail aerodynamic centre

k = eta_h * Sh / Sw               # H-tail effectiveness

Cmw_cruise = Cm_airfoil_cruise * (AR/(AR+2))   # 3D wing Cm_ac
Cmw_stall = Cm_airfoil_stall * (AR/(AR+2))

deps_dalpha = 1.62 * CLalpha / (np.pi * AR)    # downwash gradient
dalphahdalpha = 1 - deps_dalpha

CLalphah = tail_lift_slope(AR_h, eta_airfoil_h, sweep_h)   # H-tail, per rad


# ============================================================== CRUISE ======
print("=== H-tail model ===")
print("AR_h:", AR_h)
print("CLalphah [per deg]:", CLalphah*np.pi/180, "(old CFD value: 0.059)")

print("\n=== Cruise ===")
epsilon, alpha_h = downwash_and_tail_aoa(alpha_w_cruise, CL_cruise)
CLh_cruise = tail_CLh(alpha_h)
print("Downwash:", epsilon)
print("Effective H-tail AoA:", alpha_h)
print("CLh:", CLh_cruise, "(CFD:", CLh_cruise_cfd, ")")

# --- Stability ---
Xnp, CLalpha_total = neutral_point()
Xcg = Xnp - 0.05
C_m_alpha = -CLalpha_total * (Xnp - Xcg)    # pitch stability

# --- Trim at the design CG ---
Xcg1 = Xnp - STATIC_MARGIN_DESIGN           # design CG (aft end of the range)
Xcg2 = XCG_AFT_STALL_POINT                  # second point for the stall interpolation
Xcg_c = Xnp - STATIC_MARGIN_DESIGN          # design CG used for cruise

# Control moments per rad at each CG
Cmwf_c = Cmwf(Kf_h, CLtheta_h, Xcp_h, Xcg_c)            # H-tail elevator, cruise
Cmwf1 = Cmwf(Kf, CLtheta, Xcp, Xcg1)                    # elevons at Xcg1
Cmwf1_h = Cmwf(Kf_h, CLtheta_h, Xcp_h, Xcg1)            # H-tail elevator at Xcg1
Cmwf2 = Cmwf(Kf, CLtheta, Xcp, Xcg2)                    # elevons at Xcg2
Cmwf2_h = Cmwf(Kf_h, CLtheta_h, Xcp_h, Xcg2)            # H-tail elevator at Xcg2
if not USE_ELEVONS_AT_STALL:
    Cmwf1 = 0
    Cmwf2 = 0

df = trim_delta(CL_cruise, CLh_cruise, Xcg_c, Cmw_cruise, 0, Cmwf_c)

print("Xnp:", Xnp)
print("Xcg with 10% margin", Xcg_c)
print("Deflection:", np.rad2deg(df))
print("stability-margin", Xnp-Xcg_c)

# =============================================================== STALL ======
print("\n=== Stall ===")
epsilon, alpha_h = downwash_and_tail_aoa(alpha_w_stall, CL_stall)
CLh_stall = tail_CLh(alpha_h)
print("Downwash:", epsilon)
print("Effective H-tail AoA:", alpha_h)
print("CLh:", CLh_stall, "(CFD:", CLh_stall_cfd, ")")

df_fwd = np.radians(MAX_ELEVATOR_UP_STALL)
df1 = trim_delta(
    CL_stall, CLh_stall, Xcg1, Cmw_stall,
    Cmwf1, Cmwf1_h
)
df2 = trim_delta(
    CL_stall, CLh_stall, Xcg2, Cmw_stall,
    Cmwf2, Cmwf2_h
)
print("Deflection CG1:", np.rad2deg(df1))
print("Deflection CG2:", np.rad2deg(df2))

# Forward limit: linear interpolation of deflection vs CG
Xcg_fwd = Xcg1 + (df_fwd - df1)/(df2-df1)*(Xcg2-Xcg1)
print("fwd Xcg", Xcg_fwd)
print("fwd Xcg (exact, check)", Xcg_fwd_exact(CL_stall, CLh_stall, Cmw_stall, df_fwd))

# Stall deflection at the design CG
df_stall_design = trim_delta(
    CL_stall, CLh_stall, Xcg_c, Cmw_stall,
    0, Cmwf_c
)
print("Deflection at design CG:", np.rad2deg(df_stall_design))
print("Xcg in meters", Xcg_c*MGC)
