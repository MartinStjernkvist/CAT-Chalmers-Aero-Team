#%%
"""450 mm twin-boom tail re-trim + control-surface sizing optimizer (OpenVSP 3.40)."""
import itertools
import json
import os
import sys
from pathlib import Path
import numpy as np

vsp_root = r"C:\Desktop\OpenVSP-3.40.0-win64-Python3.11\OpenVSP-3.40.0-win64"
os.add_dll_directory(vsp_root)
os.add_dll_directory(os.path.join(vsp_root, "python", "openvsp", "openvsp"))
import openvsp as vsp

import time
WORK_VSP = Path("work_run.vsp3")  # Clean stem + no spaces for VSPAERO

# ==============================================================================
# CONFIGURATION — MATCHED TO YOUR .vsp3 FILE
# ==============================================================================
VSP_FILE = r"c:\Desktop\OpenVSP CAT SSRS v2\.vsp3"
STAGE = "all"  # Run "check" first -> then "tail_450" -> then "controls" (or "all")

TAIL_JSONL = Path("stage_tail_450mm.jsonl")
CTRL_JSONL = Path("stage_controls_450mm.jsonl")
OUT_PREVIEW_VSP = Path("preview_450mm_controls.vsp3")
OUT_FINAL_VSP = Path("optimized_450mm_controls.vsp3")

# Exact Geom IDs from your .vsp3 model
WING_ID = "ETATNEDZCJ"
HTAIL_ID = "CBXFOBPQMH"
VTAIL_ID = "JHFOIPCRZC"
BOOM_R_ID = "MBVHITVOKY"
BOOM_L_ID = "IYCAYNLUGR"
LIFT_IDS = {WING_ID, HTAIL_ID, VTAIL_ID}
LIFT_SET = 3

# Boom spacing update (450 mm center-to-center)
BOOM_HALF_SPACING = 0.225  # [m] -> 0.450 m total between booms

# Flight & mass parameters
V_DESIGN = 37.0       # [m/s] sprint alignment speed (fuselage level at alpha = 0)
V_LAUNCH = 14.0       # [m/s] rail-exit speed
V_LOITER = 21.0       # [m/s] loiter airspeed
V_MAX_SERVO = 48.0    # [m/s] peak sprint speed for servo hinge-moment sizing
RHO = 1.225
A_SOUND = 340.3
MU_AIR = 1.81e-5
MASS_KG = 4.0
CL_LAUNCH = 1.02      # C_L_max * margin from parameters_v8.py
X_CG_NOM = 0.077      # [m] nominal CG (35% MAC)
X_CG_FWD = 0.066      # [m] forward CG bound (30% MAC) for worst-case pitch trim
NCPU = 4

# --- Tail re-trim grid at 450 mm boom spacing (18 runs) ---
WING_INC_DEGS = [-1.5]
HTAIL_CHORDS_450 = [0.085, 0.095, 0.105]
HTAIL_INC_DEGS_450 = [-1.5, -1.25, -1.0]
VTAIL_HEIGHTS_450 = [0.16]   # [m]
VTAIL_CHORDS_450 = [0.09]          # [m]

# Fallback baseline tail if running STAGE="controls" directly without STAGE="tail_450"
DEFAULT_TAIL = dict(wing_inc=-1.5, htail_chord=0.095, htail_inc=-1.25, vtail_height=0.16, vtail_chord=0.09)

# --- Control-surface sizing sweep (3 x 2 x 3 x 3 = 54 runs, or trim lists to run faster) ---
# All chord ratios are fraction of local chord from trailing edge (e.g. 0.25 = 25% chord)
AIL_ETA_RANGES = [(0.65, 0.95), (0.70, 0.95), (0.75, 0.95)]
AIL_CHORD_FRACS = [0.18, 0.22]
ELEV_CHORD_FRACS = [0.25, 0.30, 0.35]
RUD_CHORD_FRACS = [0.35, 0.40]                       # Span eta = 0.10..0.95 on twin fins

# Control-authority targets
DEFLECT_MAX_DEG = 20.0      # Max mechanical deflection [deg]
PB_2V_MIN = 0.075           # Minimum roll helix angle pb/(2V) at 20 deg aileron [rad]
ELEV_LAUNCH_MAX_DEG = 15.0  # Max elevator to trim CL_LAUNCH at forward CG [deg]
CROSSWIND_BETA_DEG = 10.0   # 10 deg steady sideslip (or keep 12.0 and set RUD_BETA_MAX_DEG = 23.0)
RUD_BETA_MAX_DEG = 19.0
RUD_CHORD_FRACS = [0.35, 0.40, 0.45]

# Control-group gain signs for symmetric XZ pairs (verify in STAGE="check" output!)
# In OpenVSP, mirrored XZ surfaces invert normal/hinge sign:
#   +1, -1 -> symmetric deflection (both trailing edges move together)
#   +1, +1 -> antisymmetric deflection (one up, one down)
GAIN_MODES = {
    "Aileron":  (1.0,  1.0),   # Antisymmetric wing pair -> pure roll
    "Elevator": (1.0,),        # Single continuous surface -> pure pitch
    "Rudder":   (1.0,  1.0),   # Twin vertical fins -> pure yaw
}


# ==============================================================================
# HELPERS
# ==============================================================================
def _set_if_valid(analysis, name, val, setter):
    if name in vsp.GetAnalysisInputNames(analysis):
        setter(analysis, name, val)


def _get_scalar(rid, candidates):
    if not rid:
        return np.nan
    avail = set(vsp.GetAllDataNames(rid))
    for name in candidates:
        if name in avail:
            vals = vsp.GetDoubleResults(rid, name)
            if vals:
                return float(vals[0])
    return np.nan


def _set_ss_parm(geom_id, ss_id, names, val):
    """Set the first matching parameter name on subsurface ss_id."""
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        pid = vsp.FindParm(ss_id, nm, "SS_Control")
        if pid:
            vsp.SetParmVal(pid, float(val))
            return True
    for pid in vsp.GetGeomParmIDs(geom_id):
        if vsp.GetParmContainer(pid) == ss_id and vsp.GetParmName(pid) in names:
            vsp.SetParmVal(pid, float(val))
            return True
    return False


def add_control_surface(geom_id, name, eta_start, eta_end, chord_frac, debug=False):
    """Attach a trailing-edge SS_CONTROL subsurface to a WingGeom."""
    ss_id = vsp.AddSubSurf(geom_id, vsp.SS_CONTROL)
    vsp.SetSubSurfName(geom_id, ss_id, name)

    _set_ss_parm(geom_id, ss_id, "EtaFlag", 1.0)
    _set_ss_parm(geom_id, ss_id, "EtaStart", eta_start)
    _set_ss_parm(geom_id, ss_id, "EtaEnd", eta_end)
    _set_ss_parm(geom_id, ss_id, ("Abs_Rel_Flag", "AbsRelFlag"), vsp.REL)  # 1 = fraction of chord
    _set_ss_parm(geom_id, ss_id, ("SE_Const_Flag", "Const_Flag"), 1.0)
    _set_ss_parm(geom_id, ss_id, "Length_C_Start", chord_frac)
    _set_ss_parm(geom_id, ss_id, "Length_C_End", chord_frac)
    vsp.Update()

    if debug:
        c_frac = vsp.GetParmVal(vsp.FindParm(ss_id, "Length_C_Start", "SS_Control"))
        c_abs = vsp.GetParmVal(vsp.FindParm(ss_id, "Length_Start", "SS_Control"))
        print(f"  SubSurf '{name}': eta=[{eta_start:.2f}, {eta_end:.2f}], "
              f"Length_C={c_frac:.3f}, Length_abs={c_abs*1e3:.1f} mm")
    return ss_id


# 3. Make HTail a single non-mirrored span from -BOOM_HALF_SPACING to +BOOM_HALF_SPACING
def apply_model(tail_cfg, ctrl_cfg=None, debug=False):
    """Load baseline .vsp3, set 450 mm boom spacing + one-piece HTail, optionally add controls."""
    if not Path(VSP_FILE).is_file():
        raise FileNotFoundError(f"Missing VSP file: {VSP_FILE}")

    vsp.ClearVSPModel()
    vsp.ReadVSPFile(VSP_FILE)

    vsp.SetGeomName(WING_ID,  "MainWing")
    vsp.SetGeomName(HTAIL_ID, "HTail")
    vsp.SetGeomName(VTAIL_ID, "VTail")

    for gid in LIFT_IDS:
        for sid in list(vsp.GetSubSurfIDVec(gid)):
            vsp.DeleteSubSurf(gid, sid)

    # 1. Booms & V-tails at Y = +-0.225 m; HTail as ONE continuous surface (-0.225 -> +0.225 m)
    vsp.SetParmVal(BOOM_R_ID, "Y_Rel_Location", "XForm", +BOOM_HALF_SPACING)
    vsp.SetParmVal(BOOM_L_ID, "Y_Rel_Location", "XForm", -BOOM_HALF_SPACING)
    vsp.SetParmVal(VTAIL_ID,  "Y_Rel_Location", "XForm", +BOOM_HALF_SPACING)

    vsp.SetParmVal(HTAIL_ID, "Sym_Planar_Flag", "Sym", float(vsp.SYM_NONE))
    vsp.SetParmVal(HTAIL_ID, "Y_Rel_Location",  "XForm", -BOOM_HALF_SPACING)
    vsp.SetParmVal(HTAIL_ID, "Span",            "XSec_1", 2.0 * BOOM_HALF_SPACING)
    # vsp.SetParmVal(HTAIL_ID, "SectTess_U",      "XSec_1", 12.0)

    # 2. Wing/tail incidences & tail chords/heights
    vsp.SetParmVal(WING_ID,  "Y_Rel_Rotation", "XForm", float(tail_cfg["wing_inc"]))
    vsp.SetParmVal(HTAIL_ID, "Y_Rel_Rotation", "XForm", float(tail_cfg["htail_inc"]))
    vsp.SetParmVal(HTAIL_ID, "Root_Chord", "XSec_1", float(tail_cfg["htail_chord"]))
    vsp.SetParmVal(HTAIL_ID, "Tip_Chord",  "XSec_1", float(tail_cfg["htail_chord"]))
    vsp.SetParmVal(VTAIL_ID, "Span",       "XSec_1", float(tail_cfg["vtail_height"]))
    vsp.SetParmVal(VTAIL_ID, "Root_Chord", "XSec_1", float(tail_cfg["vtail_chord"]))
    vsp.SetParmVal(VTAIL_ID, "Tip_Chord",  "XSec_1", float(tail_cfg["vtail_chord"]))

    # vsp.SetParmVal(HTAIL_ID, "Tess_W", "Shape", 17.0)
    # vsp.SetParmVal(VTAIL_ID, "Tess_W", "Shape", 17.0)
    vsp.SetParmVal(WING_ID,  "SectTess_U", "XSec_1", 20.0)  # 5% half-span resolution for ailerons
    vsp.SetParmVal(HTAIL_ID, "SectTess_U", "XSec_1", 16.0)
    vsp.SetParmVal(VTAIL_ID, "SectTess_U", "XSec_1", 10.0)
    vsp.SetParmVal(HTAIL_ID, "Tess_W",     "Shape",  25.0)  # 12 chordwise panels for flap chord sweep
    vsp.SetParmVal(VTAIL_ID, "Tess_W",     "Shape",  25.0)
    
    vsp.Update()  # Commit new chords BEFORE adding subsurfaces

    # 3. Attach Aileron (pair), Elevator (single piece), and Rudder (pair)
    ss_ids = {}
    if ctrl_cfg is not None:
        ss_ids["Aileron"]  = add_control_surface(WING_ID,  "Aileron",  ctrl_cfg["ail_eta0"], ctrl_cfg["ail_eta1"], ctrl_cfg["ail_cf"], debug)
        ss_ids["Elevator"] = add_control_surface(HTAIL_ID, "Elevator", 0.05, 0.95, ctrl_cfg["elev_cf"], debug)
        ss_ids["Rudder"]   = add_control_surface(VTAIL_ID, "Rudder",   0.10, 0.95, ctrl_cfg["rud_cf"], debug)

    for gid in vsp.FindGeoms():
        vsp.SetSetFlag(gid, LIFT_SET, gid in LIFT_IDS)

    vsp.Update()
    vsp.WriteVSPFile(str(WORK_VSP))
    return ss_ids


def configure_control_groups(ss_ids, debug=False):
    """Auto-group VSPAERO control surfaces and set exact Surf_<ss_id>_*_Gain parms."""
    vsp.AutoGroupVSPAEROControlSurfaces()
    n_grp = vsp.GetNumControlSurfaceGroups()
    settings_cid = vsp.FindContainer("VSPAEROSettings", 0)
    parm_by_name = {vsp.GetParmName(p): p for p in vsp.FindContainerParmIDs(settings_cid)}

    group_map = {}
    for i in range(n_grp):
        raw_name = vsp.GetVSPAEROControlGroupName(i)
        cs_names = list(vsp.GetActiveCSNameVec(i))
        joined = (raw_name + " " + " ".join(cs_names)).lower()

        role = next((t for t in ("Aileron", "Elevator", "Rudder") if t.lower() in joined), None)
        if role and role in ss_ids:
            vsp.SetVSPAEROControlGroupName(role, i)
            sid = ss_ids[role]
            applied = []
            for k, gval in enumerate(GAIN_MODES[role]):
                pid = parm_by_name.get(f"Surf_{sid}_{k}_Gain")
                if pid:
                    vsp.SetParmVal(pid, float(gval))
                    applied.append(vsp.GetParmVal(pid))
            group_map[role] = (i, role, cs_names, applied)
        else:
            group_map[raw_name] = (i, raw_name, cs_names, [])

    vsp.Update()
    if debug:
        print("Configured control groups:", group_map)
    return group_map


def servo_torque_kgcm(area_m2, chord_m, v_max=V_MAX_SERVO, deflect_deg=DEFLECT_MAX_DEG, sf=2.0):
    """Conservative hinge-moment estimate [kg*cm] at V_max with safety factor."""
    q = 0.5 * RHO * v_max**2
    ch_delta = 0.55  # [/rad] conservative plain-hinge flap hinge-moment slope
    hinge_Nm = q * area_m2 * chord_m * ch_delta * np.deg2rad(deflect_deg)
    return float(sf * hinge_Nm / (9.81 * 0.01))


def evaluate(tail_cfg, ctrl_cfg=None, debug=False, save_path=None):
    """Run ParasiteDrag (SET_ALL) + VSPAERO stability (LIFT_SET) and compute control metrics."""
    t0 = time.perf_counter()
    ss_ids = apply_model(tail_cfg, ctrl_cfg, debug=debug)

    s_ref = float(vsp.GetParmVal(WING_ID, "TotalArea", "WingGeom"))
    b_ref = float(vsp.GetParmVal(WING_ID, "TotalSpan", "WingGeom"))
    c_ref = float(vsp.GetParmVal(WING_ID, "TotalChord", "WingGeom"))
    re_cref = RHO * V_DESIGN * c_ref / MU_AIR
    cl_target = MASS_KG * 9.81 / (0.5 * RHO * V_DESIGN**2 * s_ref)

    # 1. Parasite drag across all components
    vsp.SetAnalysisInputDefaults("ParasiteDrag")
    _set_if_valid("ParasiteDrag", "LengthUnit", [vsp.LEN_M], vsp.SetIntAnalysisInput)
    _set_if_valid("ParasiteDrag", "VelocityUnit", [vsp.V_UNIT_M_S], vsp.SetIntAnalysisInput)
    _set_if_valid("ParasiteDrag", "Vinf", [V_DESIGN], vsp.SetDoubleAnalysisInput)
    _set_if_valid("ParasiteDrag", "Sref", [s_ref], vsp.SetDoubleAnalysisInput)
    _set_if_valid("ParasiteDrag", "GeomSet", [vsp.SET_ALL], vsp.SetIntAnalysisInput)
    pd_rid = vsp.ExecAnalysis("ParasiteDrag")
    cd0 = _get_scalar(pd_rid, ("Total_CD_Total", "Total_CD"))

    # 2. VSPAERO geometry prep on lifting surfaces
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "GeomSet", [LIFT_SET])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")
    if debug:
        print(f"[{time.perf_counter()-t0:.1f}s] ComputeGeometry done")

    # 3. Reset VSPAEROSweep defaults FIRST, then configure control groups & gains
    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
    group_map = configure_control_groups(ss_ids, debug=debug) if ctrl_cfg is not None else {}

    vsp.SetIntAnalysisInput("VSPAEROSweep", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "GeomSet", [LIFT_SET])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "RefFlag", [0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Sref", [s_ref])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "bref", [b_ref])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "cref", [c_ref])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Xcg", [X_CG_NOM])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Ycg", [0.0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Zcg", [0.0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "AlphaStart", [0.0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "AlphaEnd", [0.0])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "AlphaNpts", [1])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "BetaStart", [0.0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "BetaEnd", [0.0])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "BetaNpts", [1])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "MachStart", [V_DESIGN / A_SOUND])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "MachNpts", [1])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Vinf", [V_DESIGN])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Rho", [RHO])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "ReCref", [re_cref])
    _set_if_valid("VSPAEROSweep", "ReCrefNpts", [1], vsp.SetIntAnalysisInput)
    _set_if_valid("VSPAEROSweep", "CpSliceFlag", [0], vsp.SetIntAnalysisInput)
    vsp.SetParmVal(vsp.FindContainer("VSPAEROSettings", 0), "CpSliceFlag", "VSPAERO", 0.0)
    vsp.SetIntAnalysisInput("VSPAEROSweep", "NCPU", [NCPU])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "WakeNumIter", [3])
    _set_if_valid("VSPAEROSweep", "UnsteadyType", [vsp.STABILITY_DEFAULT], vsp.SetIntAnalysisInput)
    _set_if_valid("VSPAEROSweep", "StabilityType", [vsp.STABILITY_DEFAULT], vsp.SetIntAnalysisInput)
    if debug:
        _set_if_valid("VSPAEROSweep", "RedirectFile", ["vspaero_debug.log"], vsp.SetStringAnalysisInput)
        print(f"[{time.perf_counter()-t0:.1f}s] Launching VSPAEROSweep (tail vspaero_debug.log if slow)...", flush=True)

    vsp.ExecAnalysis("VSPAEROSweep")
    if debug:
        print(f"[{time.perf_counter()-t0:.1f}s] VSPAEROSweep done")

    if save_path is not None:
        vsp.WriteVSPFile(str(save_path))

    stab_id = vsp.FindResultsID("VSPAERO_Stab", 0)
    hist_id = vsp.FindResultsID("VSPAERO_History", 0)

    cl = _get_scalar(stab_id, ("Base_Aero_CL",))
    cmy = _get_scalar(stab_id, ("Base_Aero_CMm", "Base_Aero_CMy"))
    cdi_hist = vsp.GetDoubleResults(hist_id, "CDi") if (hist_id and "CDi" in vsp.GetAllDataNames(hist_id)) else []
    cdi = float(cdi_hist[-1]) if cdi_hist else np.nan

    cl_a = _get_scalar(stab_id, ("CL_Alpha",))
    cm_a = _get_scalar(stab_id, ("CMm_Alpha", "CMy_Alpha"))
    cn_b = _get_scalar(stab_id, ("CMn_Beta",))
    cl_b = _get_scalar(stab_id, ("CMl_Beta",))    # Dihedral effect (< 0 = roll-stable)
    cl_p = _get_scalar(stab_id, ("CMl_p",))       # Roll damping (< 0)
    sm = _get_scalar(stab_id, ("SM", "SMN"))
    x_np = _get_scalar(stab_id, ("X_np",))

    out = dict(
        **tail_cfg,
        boom_spacing=2.0 * BOOM_HALF_SPACING,
        cl_target=cl_target, CL=cl, CDi=cdi, CD0=cd0, CD_total=cd0 + cdi,
        D_over_q=(cd0 + cdi) * s_ref, CMy=cmy,
        CL_alpha=cl_a, CM_alpha=cm_a, CN_beta=cn_b, CL_beta=cl_b, CL_p=cl_p,
        SM=sm, X_np=x_np,
    )

    if ctrl_cfg is not None:
        stab_keys = list(vsp.GetAllDataNames(stab_id)) if stab_id else []
        if debug:
            ctrl_keys = [k for k in stab_keys if any(t in k for t in ("Aileron", "Elevator", "Rudder", "ConGrp", "CS"))]
            print("Control derivative keys in VSPAERO_Stab:", ctrl_keys)

        def cs_deriv(coef, role):
            idx = group_map[role][0] if role in group_map else -1
            cands = (f"{coef}_{role}", f"{coef}_ConGrp_{idx + 1}", f"{coef}_ConGrp_{idx}")
            return _get_scalar(stab_id, cands)

        # Control derivatives [/rad]
        cl_da = cs_deriv("CMl", "Aileron")
        cn_da = cs_deriv("CMn", "Aileron")
        clift_da = cs_deriv("CL", "Aileron")
        cm_de = cs_deriv("CMm", "Elevator")
        cl_de = cs_deriv("CL", "Elevator")
        cn_dr = cs_deriv("CMn", "Rudder")
        cl_dr = cs_deriv("CMl", "Rudder")

        ETA_CTRL = 0.80  # Realistic plain-hinge viscous effectiveness factor vs. inviscid VLM
        X_CG_AFT = 0.088 # [m] 40% MAC aft-CG check

        # 1. Roll authority (steady helix angle pb/(2V) at max deflection)
        dmax_rad = np.deg2rad(DEFLECT_MAX_DEG)
        pb_2v = abs(ETA_CTRL * cl_da / cl_p) * dmax_rad if (np.isfinite(cl_da) and np.isfinite(cl_p) and abs(cl_p) > 1e-6) else np.nan
        p_launch_dps = np.rad2deg(pb_2v * 2.0 * V_LAUNCH / b_ref) if np.isfinite(pb_2v) else np.nan
        p_loiter_dps = np.rad2deg(pb_2v * 2.0 * V_LOITER / b_ref) if np.isfinite(pb_2v) else np.nan

        # 2. Coupled 2x2 pitch trim (includes CL_de lift loss and CG shift of CM_de)
        def elev_trim(cl_req, x_cg_test):
            if not all(np.isfinite([cl, cmy, cl_a, cm_a, cl_de, cm_de])):
                return np.nan, np.nan
            dx_c = (x_cg_test - X_CG_NOM) / c_ref
            cm0_s = cmy + cl * dx_c
            cma_s = cm_a + cl_a * dx_c
            cmde_s = cm_de + cl_de * dx_c
            A = np.array([[cl_a, ETA_CTRL * cl_de], [cma_s, ETA_CTRL * cmde_s]], dtype=float)
            if abs(np.linalg.det(A)) < 1e-8:
                return np.nan, np.nan
            d_alpha, d_elev = np.linalg.solve(A, [cl_req - cl, -cm0_s])
            return float(abs(np.rad2deg(d_elev))), float(np.rad2deg(d_alpha))

        cl_loiter = MASS_KG * 9.81 / (0.5 * RHO * V_LOITER**2 * s_ref)
        de_launch_fwd, alpha_launch_deg = elev_trim(CL_LAUNCH, X_CG_FWD)
        de_loiter_nom, alpha_loiter_deg = elev_trim(cl_loiter, X_CG_NOM)
        sm_aft = float((x_np - X_CG_AFT) / c_ref) if np.isfinite(x_np) else np.nan

        # 3. Rudder deflection required to hold CROSSWIND_BETA_DEG steady sideslip
        dr_beta = float(abs(cn_b / (ETA_CTRL * cn_dr)) * CROSSWIND_BETA_DEG) if (np.isfinite(cn_dr) and abs(cn_dr) > 1e-6) else np.nan

        # 4. Conservative servo torque estimates [kg*cm] per individual surface at V_MAX_SERVO
        ail_b = (ctrl_cfg["ail_eta1"] - ctrl_cfg["ail_eta0"]) * (b_ref / 2.0)
        ail_c = ctrl_cfg["ail_cf"] * c_ref
        elev_b = 0.90 * (2.0 * BOOM_HALF_SPACING)
        elev_c = ctrl_cfg["elev_cf"] * tail_cfg["htail_chord"]
        rud_b = 0.85 * tail_cfg["vtail_height"]
        rud_c = ctrl_cfg["rud_cf"] * tail_cfg["vtail_chord"]

        tq_ail = servo_torque_kgcm(ail_b * ail_c, ail_c)
        tq_elev = servo_torque_kgcm(elev_b * elev_c, elev_c)
        tq_rud = servo_torque_kgcm(rud_b * rud_c, rud_c)  # per rudder fin

        out.update(
            **ctrl_cfg,
            CMl_da=cl_da, CMn_da=cn_da, CL_da=clift_da,
            CMm_de=cm_de, CL_de=cl_de, CMn_dr=cn_dr, CMl_dr=cl_dr,
            pb_2V=pb_2v, roll_launch_dps=p_launch_dps, roll_loiter_dps=p_loiter_dps,
            elev_launch_fwd_deg=de_launch_fwd, elev_loiter_deg=de_loiter_nom,
            rud_12deg_beta_deg=dr_beta,
            servo_ail_kgcm=tq_ail, servo_elev_kgcm=tq_elev, servo_rud_kgcm=tq_rud,
            total_cs_area=2 * ail_b * ail_c + elev_b * elev_c + 2 * rud_b * rud_c,
        )
    return out


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_grid(grid, out_path: Path, fn):
    done = {tuple(r["key"]) for r in load_jsonl(out_path)}
    with out_path.open("a", encoding="utf-8") as f:
        for i, key in enumerate(grid, 1):
            if key in done:
                continue
            print(f"[{i}/{len(grid)}] Running {key} ...")
            res = fn(*key)
            res["key"] = list(key)
            f.write(json.dumps(res) + "\n")
            f.flush()
    return load_jsonl(out_path)


def main():
    if STAGE == "check":
        ctrl0 = dict(ail_eta0=0.60, ail_eta1=0.95, ail_cf=0.25, elev_cf=0.35, rud_cf=0.35)
        res = evaluate(DEFAULT_TAIL, ctrl0, debug=True, save_path=OUT_PREVIEW_VSP)
        print(f"\nSaved preview model with control surfaces -> {OUT_PREVIEW_VSP.resolve()}")
        print(json.dumps(res, indent=2))
        return

    tail_winner = DEFAULT_TAIL

    def _rank_tail(rows):
        valid = [
            r for r in rows
            if 0.08 <= r["SM"] <= 0.18 and abs(r["CL"] - r["cl_target"]) <= 0.04
            and abs(r["CMy"]) <= 0.025 and r["CN_beta"] >= 0.075
        ]
        valid.sort(key=lambda r: r["CD_total"])
        return valid

    if STAGE in ("tail_450", "all"):
        grid_t = list(itertools.product(
            WING_INC_DEGS, HTAIL_CHORDS_450, HTAIL_INC_DEGS_450, VTAIL_HEIGHTS_450, VTAIL_CHORDS_450
        ))
        rows_t = run_grid(
            grid_t, TAIL_JSONL,
            lambda wi, ch, hi, hv, cv: evaluate(
                dict(wing_inc=wi, htail_chord=ch, htail_inc=hi, vtail_height=hv, vtail_chord=cv)
            ),
        )
        valid_t = _rank_tail(rows_t)
        print(f"\n=== 450 mm Tail Feasible: {len(valid_t)}/{len(rows_t)} ===")
        for r in valid_t[:5]:
            print(
                f"ch={r['htail_chord']:.3f} it={r['htail_inc']:+5.2f} hv={r['vtail_height']:.2f} | "
                f"CL={r['CL']:.3f} CMy={r['CMy']:+.4f} SM={100*r['SM']:4.1f}% "
                f"CNb={r['CN_beta']:.4f} CD={r['CD_total']:.5f} D/q={r['D_over_q']:.5f}"
            )
    else:
        valid_t = _rank_tail(load_jsonl(TAIL_JSONL))

    if valid_t:
        w = valid_t[0]
        tail_winner = {k: w[k] for k in ("wing_inc", "htail_chord", "htail_inc", "vtail_height", "vtail_chord")}
    print("Using tail_winner:", tail_winner)

    if STAGE in ("controls", "all"):
        # Flat hashable keys + tail dimensions included so JSONL resume never crashes or mixes tails
        t_sig = (tail_winner["htail_chord"], tail_winner["htail_inc"], tail_winner["vtail_height"])
        grid_c = [
            (*t_sig, a0, a1, a_cf, e_cf, r_cf)
            for (a0, a1), a_cf, e_cf, r_cf in itertools.product(
                AIL_ETA_RANGES, AIL_CHORD_FRACS, ELEV_CHORD_FRACS, RUD_CHORD_FRACS
            )
        ]
        rows_c = run_grid(
            grid_c, CTRL_JSONL,
            lambda _ch, _hi, _hv, a0, a1, a_cf, e_cf, r_cf: evaluate(
                tail_winner,
                dict(ail_eta0=a0, ail_eta1=a1, ail_cf=a_cf, elev_cf=e_cf, rud_cf=r_cf),
            ),
        )
        # Filter only rows matching the active tail_winner
        rows_c = [r for r in rows_c if tuple(r["key"][:3]) == t_sig]
        valid_c = [
            r for r in rows_c
            if np.isfinite(r["pb_2V"]) and r["pb_2V"] >= PB_2V_MIN
            and np.isfinite(r["elev_launch_fwd_deg"]) and r["elev_launch_fwd_deg"] <= ELEV_LAUNCH_MAX_DEG
            and np.isfinite(r["rud_12deg_beta_deg"]) and r["rud_12deg_beta_deg"] <= RUD_BETA_MAX_DEG
        ]
        valid_c.sort(key=lambda r: (r["servo_ail_kgcm"] + r["servo_elev_kgcm"] + r["servo_rud_kgcm"], r["total_cs_area"]))
        print(f"\n=== Control Sizing Feasible: {len(valid_c)}/{len(rows_c)} ===")
        for r in valid_c[:6]:
            print(
                f"ail=[{r['ail_eta0']:.2f}-{r['ail_eta1']:.2f}]x{r['ail_cf']:.2f} "
                f"elev={r['elev_cf']:.2f} rud={r['rud_cf']:.2f} | "
                f"pb/2V={r['pb_2V']:.3f} ({r['roll_loiter_dps']:4.0f} deg/s) "
                f"de_lnch={r['elev_launch_fwd_deg']:4.1f}deg dr_12b={r['rud_12deg_beta_deg']:4.1f}deg | "
                f"srv(A/E/R)={r['servo_ail_kgcm']:.1f}/{r['servo_elev_kgcm']:.1f}/{r['servo_rud_kgcm']:.1f} kgcm"
            )
        if valid_c:
            w = valid_c[0]
            best_ctrl = {k: w[k] for k in ("ail_eta0", "ail_eta1", "ail_cf", "elev_cf", "rud_cf")}
            # Reuse evaluate(..., save_path=OUT_FINAL_VSP) so SI VSPAEROSettings + control groups save cleanly
            evaluate(tail_winner, best_ctrl, debug=False, save_path=OUT_FINAL_VSP)
            print(f"\nSaved final 450 mm model with control surfaces -> {OUT_FINAL_VSP.resolve()}")


if __name__ == "__main__":
    main()