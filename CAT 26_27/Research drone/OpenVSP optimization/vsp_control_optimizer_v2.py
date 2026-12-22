#%%
"""Control-surface sizing optimizer on a finalized OpenVSP tail model (OpenVSP 3.40)."""
import itertools
import json
import os
import time
from pathlib import Path
import numpy as np

vsp_root = r"C:\Desktop\OpenVSP-3.40.0-win64-Python3.11\OpenVSP-3.40.0-win64"
os.add_dll_directory(vsp_root)
os.add_dll_directory(os.path.join(vsp_root, "python", "openvsp", "openvsp"))
import openvsp as vsp

# ==============================================================================
# CONFIGURATION
# ==============================================================================
IN_TAIL_VSP = Path("optimized_tail.vsp3")  # Output from vsp_tail_optimizer.py
STAGE = "controls"                            # "check" (1 run) -> "controls"

WORK_VSP = Path("work_ctrl_run.vsp3")
CTRL_JSONL = Path("control_sweep.jsonl")
OUT_PREVIEW_VSP = Path("preview_controls.vsp3")
OUT_FINAL_VSP = Path("optimized_controls.vsp3")

# Geom IDs & set
WING_ID, HTAIL_ID, VTAIL_ID = "ETATNEDZCJ", "CBXFOBPQMH", "JHFOIPCRZC"
LIFT_IDS = {WING_ID, HTAIL_ID, VTAIL_ID}
LIFT_SET = 3

# Flight, mass & CG envelope
V_DESIGN, V_LAUNCH, V_LOITER, V_MAX_SERVO = 37.0, 14.0, 21.0, 48.0
RHO, A_SOUND, MU_AIR = 1.225, 340.3, 1.81e-5
MASS_KG, CL_LAUNCH = 4.0, 1.02
X_CG_NOM, X_CG_FWD, X_CG_AFT = 0.077, 0.066, 0.088
ETA_CTRL = 0.80  # Plain-hinge viscous effectiveness factor vs. inviscid VLM
NCPU = 6

# Control-surface span limits & sweep grid (3 x 2 x 3 x 3 = 54 runs)
ELEV_ETA = (0.05, 0.95)
RUD_ETA = (0.10, 0.95)
AIL_ETA_RANGES = [(0.65, 0.95), (0.70, 0.95), (0.75, 0.95)]
AIL_CHORD_FRACS = [0.18, 0.22]
ELEV_CHORD_FRACS = [0.25, 0.30, 0.35]
RUD_CHORD_FRACS = [0.35, 0.40, 0.45]

# Control-authority & stability targets
DEFLECT_MAX_DEG = 20.0
PB_2V_MIN = 0.075
ELEV_LAUNCH_MAX_DEG = 15.0
CROSSWIND_BETA_DEG = 10.0
RUD_BETA_MAX_DEG = 19.0
SM_AFT_MIN = 0.08

# Symmetric/antisymmetric VSPAERO gains (one-piece Elevator has 1 surface)
GAIN_MODES = {"Aileron": (1.0, 1.0), "Elevator": (1.0,), "Rudder": (1.0, 1.0)}


# ==============================================================================
# HELPERS
# ==============================================================================
def _set_inputs(analysis, ints=(), doubles=()):
    valid = set(vsp.GetAnalysisInputNames(analysis))
    for k, v in ints:
        if k in valid:
            vsp.SetIntAnalysisInput(analysis, k, [int(v)])
    for k, v in doubles:
        if k in valid:
            vsp.SetDoubleAnalysisInput(analysis, k, [float(v)])


def _get_scalar(rid, candidates):
    avail = set(vsp.GetAllDataNames(rid)) if rid else set()
    for name in candidates:
        if name in avail:
            vals = vsp.GetDoubleResults(rid, name)
            if vals:
                return float(vals[0])
    return np.nan


def _set_ss_parm(ss_id, name, val):
    pid = vsp.FindParm(ss_id, name, "SS_Control")
    if pid:
        vsp.SetParmVal(pid, float(val))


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


def servo_torque_kgcm(area_m2, chord_m, sf=2.0):
    """Conservative plain-hinge torque [kg*cm] at V_MAX_SERVO and DEFLECT_MAX_DEG."""
    hinge_Nm = 0.5 * RHO * V_MAX_SERVO**2 * area_m2 * chord_m * 0.55 * np.deg2rad(DEFLECT_MAX_DEG)
    return float(sf * hinge_Nm / (9.81 * 0.01))


# ==============================================================================
# MODEL & EVALUATION
# ==============================================================================
def add_control_surface(geom_id, name, eta0, eta1, chord_frac, debug=False):
    ss_id = vsp.AddSubSurf(geom_id, vsp.SS_CONTROL)
    vsp.SetSubSurfName(geom_id, ss_id, name)
    for k, v in (
        ("EtaFlag", 1.0), ("EtaStart", eta0), ("EtaEnd", eta1),
        ("Abs_Rel_Flag", vsp.REL), ("SE_Const_Flag", 1.0),
        ("Length_C_Start", chord_frac), ("Length_C_End", chord_frac),
    ):
        _set_ss_parm(ss_id, k, v)
    vsp.Update()
    if debug:
        c_frac = vsp.GetParmVal(vsp.FindParm(ss_id, "Length_C_Start", "SS_Control"))
        c_abs = vsp.GetParmVal(vsp.FindParm(ss_id, "Length_Start", "SS_Control"))
        print(f"  SubSurf '{name}': eta=[{eta0:.2f}, {eta1:.2f}], Length_C={c_frac:.3f}, Length_abs={c_abs*1e3:.1f} mm")
    return ss_id


def read_tail_signature():
    """Read tail geometry directly from IN_TAIL_VSP so cache keys stay tied to the active tail."""
    if not IN_TAIL_VSP.is_file():
        raise FileNotFoundError(f"Run vsp_tail_optimizer.py first to generate {IN_TAIL_VSP}")
    vsp.ClearVSPModel()
    vsp.ReadVSPFile(str(IN_TAIL_VSP))
    if int(vsp.GetParmVal(HTAIL_ID, "Sym_Planar_Flag", "Sym")) != vsp.SYM_NONE:
        raise RuntimeError(f"{IN_TAIL_VSP} still has symmetric HTail; generate it with vsp_tail_optimizer.py first.")
    return (
        round(float(vsp.GetParmVal(HTAIL_ID, "Span", "XSec_1")), 4),
        round(float(vsp.GetParmVal(HTAIL_ID, "Root_Chord", "XSec_1")), 4),
        round(float(vsp.GetParmVal(VTAIL_ID, "Span", "XSec_1")), 4),
        round(float(vsp.GetParmVal(VTAIL_ID, "Root_Chord", "XSec_1")), 4),
    )


def configure_control_groups(ss_ids, debug=False):
    vsp.AutoGroupVSPAEROControlSurfaces()
    settings_cid = vsp.FindContainer("VSPAEROSettings", 0)
    parm_by_name = {vsp.GetParmName(p): p for p in vsp.FindContainerParmIDs(settings_cid)}
    group_map = {}
    for i in range(vsp.GetNumControlSurfaceGroups()):
        cs_names = list(vsp.GetActiveCSNameVec(i))
        joined = (vsp.GetVSPAEROControlGroupName(i) + " " + " ".join(cs_names)).lower()
        role = next((r for r in GAIN_MODES if r.lower() in joined), None)
        if role and role in ss_ids:
            vsp.SetVSPAEROControlGroupName(role, i)
            applied = []
            for k, gval in enumerate(GAIN_MODES[role]):
                pid = parm_by_name.get(f"Surf_{ss_ids[role]}_{k}_Gain")
                if pid:
                    vsp.SetParmVal(pid, float(gval))
                    applied.append(vsp.GetParmVal(pid))
            group_map[role] = (i, cs_names, applied)
    vsp.Update()
    if debug:
        print("Control groups:", group_map)
    missing_roles = set(ss_ids) - set(group_map)
    if missing_roles:
        raise RuntimeError(f"Failed to map VSPAERO control groups for: {missing_roles}")
    return group_map


def evaluate(ail_eta0, ail_eta1, ail_cf, elev_cf, rud_cf, debug=False, save_path=None):
    t0 = time.perf_counter()
    vsp.ClearVSPModel()
    vsp.ReadVSPFile(str(IN_TAIL_VSP))

    for gid in LIFT_IDS:
        for sid in list(vsp.GetSubSurfIDVec(gid)):
            vsp.DeleteSubSurf(gid, sid)
    for gid in vsp.FindGeoms():
        vsp.SetSetFlag(gid, LIFT_SET, gid in LIFT_IDS)

    ss_ids = {
        "Aileron":  add_control_surface(WING_ID,  "Aileron",  ail_eta0, ail_eta1, ail_cf, debug),
        "Elevator": add_control_surface(HTAIL_ID, "Elevator", ELEV_ETA[0], ELEV_ETA[1], elev_cf, debug),
        "Rudder":   add_control_surface(VTAIL_ID, "Rudder",   RUD_ETA[0],  RUD_ETA[1],  rud_cf, debug),
    }
    vsp.Update()
    vsp.WriteVSPFile(str(WORK_VSP))

    # Read actual geometry dimensions from the loaded model
    s_ref = float(vsp.GetParmVal(WING_ID, "TotalArea", "WingGeom"))
    b_ref = float(vsp.GetParmVal(WING_ID, "TotalSpan", "WingGeom"))
    c_ref = float(vsp.GetParmVal(WING_ID, "TotalChord", "WingGeom"))
    ht_span = float(vsp.GetParmVal(HTAIL_ID, "Span", "XSec_1"))
    ht_chord = float(vsp.GetParmVal(HTAIL_ID, "Root_Chord", "XSec_1"))
    vt_height = float(vsp.GetParmVal(VTAIL_ID, "Span", "XSec_1"))
    vt_chord = float(vsp.GetParmVal(VTAIL_ID, "Root_Chord", "XSec_1"))

    # VSPAERO geometry + stability with control perturbations
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    _set_inputs("VSPAEROComputeGeometry", ints=[("AnalysisMethod", vsp.VORTEX_LATTICE), ("GeomSet", LIFT_SET)])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")

    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
    group_map = configure_control_groups(ss_ids, debug=debug)
    vsp.SetParmVal(vsp.FindContainer("VSPAEROSettings", 0), "CpSliceFlag", "VSPAERO", 0.0)
    _set_inputs(
        "VSPAEROSweep",
        ints=[
            ("AnalysisMethod", vsp.VORTEX_LATTICE), ("GeomSet", LIFT_SET), ("RefFlag", 0),
            ("AlphaNpts", 1), ("BetaNpts", 1), ("MachNpts", 1), ("ReCrefNpts", 1),
            ("CpSliceFlag", 0), ("NCPU", NCPU), ("WakeNumIter", 3),
            ("UnsteadyType", vsp.STABILITY_DEFAULT), ("StabilityType", vsp.STABILITY_DEFAULT),
        ],
        doubles=[
            ("Sref", s_ref), ("bref", b_ref), ("cref", c_ref),
            ("Xcg", X_CG_NOM), ("Ycg", 0.0), ("Zcg", 0.0),
            ("AlphaStart", 0.0), ("AlphaEnd", 0.0), ("BetaStart", 0.0), ("BetaEnd", 0.0),
            ("MachStart", V_DESIGN / A_SOUND), ("Vinf", V_DESIGN), ("Rho", RHO),
            ("ReCref", RHO * V_DESIGN * c_ref / MU_AIR),
        ],
    )
    vsp.ExecAnalysis("VSPAEROSweep")
    if save_path is not None:
        vsp.WriteVSPFile(str(save_path))

    stab_id = vsp.FindResultsID("VSPAERO_Stab", 0)
    cl = _get_scalar(stab_id, ("Base_Aero_CL",))
    cmy = _get_scalar(stab_id, ("Base_Aero_CMm", "Base_Aero_CMy"))
    cl_a = _get_scalar(stab_id, ("CL_Alpha",))
    cm_a = _get_scalar(stab_id, ("CMm_Alpha", "CMy_Alpha"))
    cn_b = _get_scalar(stab_id, ("CMn_Beta",))
    cl_p = _get_scalar(stab_id, ("CMl_p",))
    sm = _get_scalar(stab_id, ("SM", "SMN"))
    x_np = _get_scalar(stab_id, ("X_np",))

    def cs_d(coef, role):
        idx = group_map[role][0] if role in group_map else -1
        return _get_scalar(stab_id, (f"{coef}_{role}", f"{coef}_ConGrp_{idx + 1}", f"{coef}_ConGrp_{idx}"))

    cl_da, clift_da = cs_d("CMl", "Aileron"), cs_d("CL", "Aileron")
    cm_de, cl_de = cs_d("CMm", "Elevator"), cs_d("CL", "Elevator")
    cn_dr = cs_d("CMn", "Rudder")

    # 1. Roll authority
    pb_2v = abs(ETA_CTRL * cl_da / cl_p) * np.deg2rad(DEFLECT_MAX_DEG) if (np.isfinite(cl_da) and np.isfinite(cl_p) and abs(cl_p) > 1e-6) else np.nan
    roll_loiter_dps = float(np.rad2deg(pb_2v * 2.0 * V_LOITER / b_ref)) if np.isfinite(pb_2v) else np.nan

    # 2. Coupled 2x2 pitch trim (launch at fwd CG, loiter at nom CG)
    def elev_trim(cl_req, x_cg_test):
        if not all(np.isfinite([cl, cmy, cl_a, cm_a, cl_de, cm_de])):
            return np.nan, np.nan
        dx_c = (x_cg_test - X_CG_NOM) / c_ref
        A = np.array([[cl_a, ETA_CTRL * cl_de], [cm_a + cl_a * dx_c, ETA_CTRL * (cm_de + cl_de * dx_c)]], float)
        if abs(np.linalg.det(A)) < 1e-8:
            return np.nan, np.nan
        d_alpha, d_elev = np.linalg.solve(A, [cl_req - cl, -(cmy + cl * dx_c)])
        return float(abs(np.rad2deg(d_elev))), float(np.rad2deg(d_alpha))

    cl_loiter = MASS_KG * 9.81 / (0.5 * RHO * V_LOITER**2 * s_ref)
    de_launch_fwd, alpha_launch = elev_trim(CL_LAUNCH, X_CG_FWD)
    de_loiter, alpha_loiter = elev_trim(cl_loiter, X_CG_NOM)

    # 3. Crosswind rudder deflection
    dr_beta = float(abs(cn_b / (ETA_CTRL * cn_dr)) * CROSSWIND_BETA_DEG) if (np.isfinite(cn_dr) and abs(cn_dr) > 1e-6) else np.nan

    # 4. Peak servo torques [kg*cm] per surface at V_MAX_SERVO
    ail_b, ail_c = (ail_eta1 - ail_eta0) * (b_ref / 2.0), ail_cf * c_ref
    elev_b, elev_c = (ELEV_ETA[1] - ELEV_ETA[0]) * ht_span, elev_cf * ht_chord
    rud_b, rud_c = (RUD_ETA[1] - RUD_ETA[0]) * vt_height, rud_cf * vt_chord
    tq_ail = servo_torque_kgcm(ail_b * ail_c, ail_c)
    tq_elev = servo_torque_kgcm(elev_b * elev_c, elev_c)
    tq_rud = servo_torque_kgcm(rud_b * rud_c, rud_c)

    if debug:
        print(f"Completed in {time.perf_counter() - t0:.1f} s")

    return dict(
        boom_spacing=ht_span, ail_eta0=ail_eta0, ail_eta1=ail_eta1, ail_cf=ail_cf,
        elev_cf=elev_cf, rud_cf=rud_cf, SM=sm,
        SM_aft=float((x_np - X_CG_AFT) / c_ref) if np.isfinite(x_np) else np.nan,
        CMl_da=cl_da, CL_da=clift_da, CMm_de=cm_de, CL_de=cl_de, CMn_dr=cn_dr,
        pb_2V=pb_2v, roll_loiter_dps=roll_loiter_dps,
        elev_launch_fwd_deg=de_launch_fwd, alpha_launch_deg=alpha_launch,
        elev_loiter_deg=de_loiter, alpha_loiter_deg=alpha_loiter,
        rud_beta_deg=dr_beta,
        servo_ail_kgcm=tq_ail, servo_elev_kgcm=tq_elev, servo_rud_kgcm=tq_rud,
        total_cs_area=2 * ail_b * ail_c + elev_b * elev_c + 2 * rud_b * rud_c,
    )


def main():
    tail_sig = read_tail_signature()
    print(f"Loaded {IN_TAIL_VSP} | HTail={tail_sig[0]:.3f}x{tail_sig[1]:.3f} m, VTail={tail_sig[2]:.3f}x{tail_sig[3]:.3f} m")

    if STAGE == "check":
        res = evaluate(0.65, 0.95, 0.22, 0.30, 0.40, debug=True, save_path=OUT_PREVIEW_VSP)
        print(f"\nSaved preview -> {OUT_PREVIEW_VSP.resolve()}")
        print(json.dumps(res, indent=2))
        return

    grid = [
        (*tail_sig, a0, a1, a_cf, e_cf, r_cf)
        for (a0, a1), a_cf, e_cf, r_cf in itertools.product(
            AIL_ETA_RANGES, AIL_CHORD_FRACS, ELEV_CHORD_FRACS, RUD_CHORD_FRACS
        )
    ]
    rows = run_grid(grid, CTRL_JSONL, lambda _hs, _hc, _vh, _vc, *ctrl: evaluate(*ctrl))
    rows = [r for r in rows if tuple(r["key"][:4]) == tail_sig]

    valid = [
        r for r in rows
        if np.isfinite(r["SM_aft"]) and r["SM_aft"] >= SM_AFT_MIN
        and np.isfinite(r["pb_2V"]) and r["pb_2V"] >= PB_2V_MIN
        and np.isfinite(r["elev_launch_fwd_deg"]) and r["elev_launch_fwd_deg"] <= ELEV_LAUNCH_MAX_DEG
        and np.isfinite(r["rud_beta_deg"]) and r["rud_beta_deg"] <= RUD_BETA_MAX_DEG
    ]
    valid.sort(key=lambda r: (r["servo_ail_kgcm"] + r["servo_elev_kgcm"] + r["servo_rud_kgcm"], r["total_cs_area"]))

    print(f"\n=== Control Sizing Feasible: {len(valid)}/{len(rows)} ===")
    for r in valid[:6]:
        print(
            f"ail=[{r['ail_eta0']:.2f}-{r['ail_eta1']:.2f}]x{r['ail_cf']:.2f} "
            f"elev={r['elev_cf']:.2f} rud={r['rud_cf']:.2f} | "
            f"pb/2V={r['pb_2V']:.3f} ({r['roll_loiter_dps']:3.0f} deg/s) "
            f"de_lnch={r['elev_launch_fwd_deg']:4.1f}deg (a={r['alpha_launch_deg']:4.1f}deg) "
            f"dr_{CROSSWIND_BETA_DEG:.0f}b={r['rud_beta_deg']:4.1f}deg | "
            f"srv(A/E/R)={r['servo_ail_kgcm']:.1f}/{r['servo_elev_kgcm']:.1f}/{r['servo_rud_kgcm']:.1f} kgcm"
        )
    if valid:
        w = valid[0]
        evaluate(w["ail_eta0"], w["ail_eta1"], w["ail_cf"], w["elev_cf"], w["rud_cf"], save_path=OUT_FINAL_VSP)
        print(f"\nSaved final model -> {OUT_FINAL_VSP.resolve()}")


if __name__ == "__main__":
    main()