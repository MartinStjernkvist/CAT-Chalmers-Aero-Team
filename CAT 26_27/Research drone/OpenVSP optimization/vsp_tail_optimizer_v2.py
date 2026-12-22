#%%
"""Two-stage twin-boom tail & incidence optimizer (OpenVSP 3.40)."""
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
VSP_FILE = r"c:\Desktop\OpenVSP CAT SSRS v2\.vsp3"
STAGE = "both"  # "check" (1 run) -> "stage1", "stage2", or "both"

WORK_VSP = Path("work_tail_run.vsp3")
STAGE1_JSONL = Path("tail_stage1.jsonl")
STAGE2_JSONL = Path("tail_stage2.jsonl")
OUT_TAIL_VSP = Path("optimized_tail.vsp3")

# Geom IDs from baseline .vsp3
WING_ID, HTAIL_ID, VTAIL_ID = "ETATNEDZCJ", "CBXFOBPQMH", "JHFOIPCRZC"
BOOM_R_ID, BOOM_L_ID = "MBVHITVOKY", "IYCAYNLUGR"
LIFT_IDS = {WING_ID, HTAIL_ID, VTAIL_ID}
LIFT_SET = 3

# Design parameters
BOOM_SPACING = 0.450  # [m] center-to-center distance between tailbooms
V_DESIGN = 37.0       # [m/s] sprint speed (fuselage level at alpha = 0 deg)
RHO, A_SOUND, MU_AIR = 1.225, 340.3, 1.81e-5
MASS_KG = 4.0
X_CG, X_CG_AFT = 0.077, 0.088  # [m] 35% nominal / 40% aft MAC
NCPU = 6

# Stage 1 baseline V-tail & longitudinal sweep (3 x 4 x 4 = 48 runs)
BASE_VTAIL_H, BASE_VTAIL_C = 0.16, 0.09
WING_INC_DEGS = [-1.75, -1.5, -1.25]
HTAIL_CHORDS = [0.080, 0.090, 0.100, 0.110]
HTAIL_INC_DEGS = [-1.5, -1.25, -1.0, -0.75]

# Stage 2 directional sweep (4 x 3 = 12 runs)
VTAIL_HEIGHTS = [0.13, 0.15, 0.17, 0.19]
VTAIL_CHORDS = [0.080, 0.090, 0.105]

# Acceptance constraints
SM_MIN, SM_MAX, SM_AFT_MIN = 0.13, 0.18, 0.08
CL_TOL, CM_TOL, CNB_MIN = 0.03, 0.015, 0.1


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


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_sweep(grid, out_path: Path, fn):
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


# ==============================================================================
# GEOMETRY & EVALUATION
# ==============================================================================
def apply_geometry(wing_inc, htail_chord, htail_inc, vtail_height=BASE_VTAIL_H, vtail_chord=BASE_VTAIL_C):
    if not Path(VSP_FILE).is_file():
        raise FileNotFoundError(f"Missing VSP file: {VSP_FILE}")
    vsp.ClearVSPModel()
    vsp.ReadVSPFile(VSP_FILE)

    all_geoms = set(vsp.FindGeoms())
    if LIFT_IDS - all_geoms:
        raise RuntimeError(f"Missing Geom IDs {LIFT_IDS - all_geoms} in {VSP_FILE}")

    vsp.SetGeomName(WING_ID, "MainWing")
    vsp.SetGeomName(HTAIL_ID, "HTail")
    vsp.SetGeomName(VTAIL_ID, "VTail")
    for gid in LIFT_IDS:
        for sid in list(vsp.GetSubSurfIDVec(gid)):
            vsp.DeleteSubSurf(gid, sid)

    # Boom spacing + single continuous HTail spanning -half -> +half
    half = BOOM_SPACING / 2.0
    vsp.SetParmVal(BOOM_R_ID, "Y_Rel_Location", "XForm", +half)
    vsp.SetParmVal(BOOM_L_ID, "Y_Rel_Location", "XForm", -half)
    vsp.SetParmVal(VTAIL_ID,  "Y_Rel_Location", "XForm", +half)
    vsp.SetParmVal(HTAIL_ID,  "Sym_Planar_Flag", "Sym", float(vsp.SYM_NONE))
    vsp.SetParmVal(HTAIL_ID,  "Y_Rel_Location",  "XForm", -half)
    vsp.SetParmVal(HTAIL_ID,  "Span",            "XSec_1", BOOM_SPACING)

    # Incidences, tail dims & refined VLM mesh
    vsp.SetParmVal(WING_ID,  "Y_Rel_Rotation", "XForm", float(wing_inc))
    vsp.SetParmVal(HTAIL_ID, "Y_Rel_Rotation", "XForm", float(htail_inc))
    vsp.SetParmVal(HTAIL_ID, "Root_Chord", "XSec_1", float(htail_chord))
    vsp.SetParmVal(HTAIL_ID, "Tip_Chord",  "XSec_1", float(htail_chord))
    vsp.SetParmVal(VTAIL_ID, "Span",       "XSec_1", float(vtail_height))
    vsp.SetParmVal(VTAIL_ID, "Root_Chord", "XSec_1", float(vtail_chord))
    vsp.SetParmVal(VTAIL_ID, "Tip_Chord",  "XSec_1", float(vtail_chord))

    vsp.SetParmVal(WING_ID,  "SectTess_U", "XSec_1", 20.0)
    vsp.SetParmVal(HTAIL_ID, "SectTess_U", "XSec_1", 16.0)
    vsp.SetParmVal(VTAIL_ID, "SectTess_U", "XSec_1", 10.0)
    vsp.SetParmVal(HTAIL_ID, "Tess_W",     "Shape",  25.0)
    vsp.SetParmVal(VTAIL_ID, "Tess_W",     "Shape",  25.0)

    for gid in all_geoms:
        vsp.SetSetFlag(gid, LIFT_SET, gid in LIFT_IDS)
    vsp.Update()
    vsp.WriteVSPFile(str(WORK_VSP))


def evaluate(wing_inc, htail_chord, htail_inc, vtail_height=BASE_VTAIL_H, vtail_chord=BASE_VTAIL_C, debug=False, save_path=None):
    t0 = time.perf_counter()
    apply_geometry(wing_inc, htail_chord, htail_inc, vtail_height, vtail_chord)

    s_ref = float(vsp.GetParmVal(WING_ID, "TotalArea", "WingGeom"))
    b_ref = float(vsp.GetParmVal(WING_ID, "TotalSpan", "WingGeom"))
    c_ref = float(vsp.GetParmVal(WING_ID, "TotalChord", "WingGeom"))
    cl_target = MASS_KG * 9.81 / (0.5 * RHO * V_DESIGN**2 * s_ref)

    # 1. Parasite drag (all components, SI units)
    vsp.SetAnalysisInputDefaults("ParasiteDrag")
    _set_inputs(
        "ParasiteDrag",
        ints=[("LengthUnit", vsp.LEN_M), ("VelocityUnit", vsp.V_UNIT_M_S), ("GeomSet", vsp.SET_ALL)],
        doubles=[("Vinf", V_DESIGN), ("Sref", s_ref)],
    )
    cd0 = _get_scalar(vsp.ExecAnalysis("ParasiteDrag"), ("Total_CD_Total", "Total_CD"))

    # 2. VSPAERO VLM stability (lifting surfaces only)
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    _set_inputs("VSPAEROComputeGeometry", ints=[("AnalysisMethod", vsp.VORTEX_LATTICE), ("GeomSet", LIFT_SET)])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")

    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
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
            ("Xcg", X_CG), ("Ycg", 0.0), ("Zcg", 0.0),
            ("AlphaStart", 0.0), ("AlphaEnd", 0.0), ("BetaStart", 0.0), ("BetaEnd", 0.0),
            ("MachStart", V_DESIGN / A_SOUND), ("Vinf", V_DESIGN), ("Rho", RHO),
            ("ReCref", RHO * V_DESIGN * c_ref / MU_AIR),
        ],
    )
    vsp.ExecAnalysis("VSPAEROSweep")
    if save_path is not None:
        vsp.WriteVSPFile(str(save_path))

    stab_id = vsp.FindResultsID("VSPAERO_Stab", 0)
    hist_id = vsp.FindResultsID("VSPAERO_History", 0)
    cdi_hist = vsp.GetDoubleResults(hist_id, "CDi") if (hist_id and "CDi" in vsp.GetAllDataNames(hist_id)) else []
    cdi = float(cdi_hist[-1]) if cdi_hist else np.nan

    cl = _get_scalar(stab_id, ("Base_Aero_CL",))
    cmy = _get_scalar(stab_id, ("Base_Aero_CMm", "Base_Aero_CMy"))
    cl_a = _get_scalar(stab_id, ("CL_Alpha",))
    cm_a = _get_scalar(stab_id, ("CMm_Alpha", "CMy_Alpha"))
    cn_b = _get_scalar(stab_id, ("CMn_Beta",))
    cl_b = _get_scalar(stab_id, ("CMl_Beta",))
    sm = _get_scalar(stab_id, ("SM", "SMN"))
    x_np = _get_scalar(stab_id, ("X_np",))
    if not np.isfinite(sm) and np.isfinite(cl_a) and np.isfinite(cm_a) and abs(cl_a) > 1e-6:
        sm = -cm_a / cl_a
        x_np = X_CG + sm * c_ref

    if debug:
        print(f"Completed in {time.perf_counter() - t0:.1f} s")

    return dict(
        boom_spacing=BOOM_SPACING, wing_inc=wing_inc, htail_chord=htail_chord,
        htail_inc=htail_inc, vtail_height=vtail_height, vtail_chord=vtail_chord,
        cl_target=cl_target, CL=cl, CDi=cdi, CD0=cd0, CD_total=cd0 + cdi,
        D_over_q=(cd0 + cdi) * s_ref, CMy=cmy, CL_alpha=cl_a, CM_alpha=cm_a,
        CN_beta=cn_b, CL_beta=cl_b, SM=sm,
        SM_aft=float((x_np - X_CG_AFT) / c_ref) if np.isfinite(x_np) else np.nan, X_np=x_np,
    )


def _rank(rows, check_yaw=False):
    valid = [
        r for r in rows
        if r.get("boom_spacing") == BOOM_SPACING
        and np.isfinite(r["SM"]) and SM_MIN <= r["SM"] <= SM_MAX
        and np.isfinite(r.get("SM_aft", np.nan)) and r["SM_aft"] >= SM_AFT_MIN
        and np.isfinite(r["CL"]) and abs(r["CL"] - r["cl_target"]) <= CL_TOL
        and np.isfinite(r["CMy"]) and abs(r["CMy"]) <= CM_TOL
        and (not check_yaw or (np.isfinite(r["CN_beta"]) and r["CN_beta"] >= CNB_MIN))
    ]
    valid.sort(key=lambda r: r["CD_total"])
    return valid


def main():
    if STAGE == "check":
        print(json.dumps(evaluate(-1.5, 0.095, -1.25, debug=True), indent=2))
        return

    if STAGE in ("stage1", "both"):
        grid1 = [(BOOM_SPACING, wi, hc, hi) for wi, hc, hi in itertools.product(WING_INC_DEGS, HTAIL_CHORDS, HTAIL_INC_DEGS)]
        rows1 = run_sweep(grid1, STAGE1_JSONL, lambda _bs, wi, hc, hi: evaluate(wi, hc, hi))
    else:
        rows1 = load_jsonl(STAGE1_JSONL)

    best1 = _rank(rows1, check_yaw=False)
    print(f"\n=== Stage 1 feasible (boom={BOOM_SPACING*1e3:.0f} mm): {len(best1)} ===")
    for r in best1[:5]:
        print(
            f"iw={r['wing_inc']:+5.2f} ch={r['htail_chord']:.3f} it={r['htail_inc']:+5.2f} | "
            f"CL={r['CL']:.3f} CMy={r['CMy']:+.4f} SM={100*r['SM']:4.1f}% (aft {100*r['SM_aft']:3.1f}%) "
            f"CD={r['CD_total']:.5f} D/q={r['D_over_q']:.5f}"
        )
    if STAGE == "stage1" or not best1:
        return

    w1 = best1[0]
    sig = (BOOM_SPACING, w1["wing_inc"], w1["htail_chord"], w1["htail_inc"])
    grid2 = [(*sig, vh, vc) for vh, vc in itertools.product(VTAIL_HEIGHTS, VTAIL_CHORDS)]
    rows2 = [r for r in run_sweep(grid2, STAGE2_JSONL, lambda _bs, wi, hc, hi, vh, vc: evaluate(wi, hc, hi, vh, vc)) if tuple(r["key"][:4]) == sig]

    best2 = _rank(rows2, check_yaw=True)
    print(f"\n=== Stage 2 feasible: {len(best2)}/{len(rows2)} ===")
    for r in best2[:5]:
        print(
            f"hv={r['vtail_height']:.2f} cv={r['vtail_chord']:.3f} | "
            f"CNb={r['CN_beta']:.4f} CLb={r['CL_beta']:+.4f} SM={100*r['SM']:4.1f}% "
            f"CMy={r['CMy']:+.4f} CD={r['CD_total']:.5f} D/q={r['D_over_q']:.5f}"
        )
    if best2:
        w = best2[0]
        evaluate(w["wing_inc"], w["htail_chord"], w["htail_inc"], w["vtail_height"], w["vtail_chord"], save_path=OUT_TAIL_VSP)
        print(f"\nSaved winning tail model -> {OUT_TAIL_VSP.resolve()}")


if __name__ == "__main__":
    main()