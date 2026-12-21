#%%
"""Two-stage OpenVSP tail & incidence optimizer for 450 mm twin-boom layout (OpenVSP 3.40)."""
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
STAGE = "check"  # Run "check" (1 run) first -> then "stage1", "stage2", or "both"

WORK_VSP = Path("work_tail_run.vsp3")
STAGE1_JSONL = Path("stage1_450mm_long.jsonl")
STAGE2_JSONL = Path("stage2_450mm_dir.jsonl")
OUT_BEST_VSP = Path("optimized_tail_450mm.vsp3")

# Exact Geom IDs from your .vsp3 file
WING_ID = "ETATNEDZCJ"
HTAIL_ID = "CBXFOBPQMH"
VTAIL_ID = "JHFOIPCRZC"
BOOM_R_ID = "MBVHITVOKY"
BOOM_L_ID = "IYCAYNLUGR"
LIFT_IDS = {WING_ID, HTAIL_ID, VTAIL_ID}
LIFT_SET = 3

# 450 mm twin-boom spacing
BOOM_HALF_SPACING = 0.225  # [m] -> 0.450 m center-to-center

# Reference flight condition (fuselage level at alpha = 0 deg)
V_DESIGN = 37.0       # [m/s]
RHO = 1.225           # [kg/m^3]
A_SOUND = 340.3       # [m/s]
MU_AIR = 1.81e-5      # [Pa*s]
MASS_KG = 4.0         # [kg]
X_CG = 0.077          # [m] 35% MAC nominal CG
X_CG_AFT = 0.088      # [m] 40% MAC aft-CG check
NCPU = 1

# Stage 1 baseline V-tail (used while sweeping wing incidence & H-tail)
BASE_VTAIL_H = 0.16   # [m]
BASE_VTAIL_C = 0.09   # [m]

# Stage 1 grid: 3 x 4 x 4 = 48 runs (~10-14 min at NCPU=1)
# Centered around iw = -1.5 deg where E195 hits CL ~ 0.106 at 37 m/s
WING_INC_DEGS = [-1.75, -1.5, -1.25]
HTAIL_CHORDS = [0.080, 0.090, 0.100, 0.110]
HTAIL_INC_DEGS = [-1.5, -1.25, -1.0, -0.75]

# Stage 2 grid: 4 x 3 = 12 runs (~3 min at NCPU=1)
VTAIL_HEIGHTS = [0.13, 0.15, 0.17, 0.19]
VTAIL_CHORDS = [0.080, 0.090, 0.105]

# Stability & trim acceptance bands
SM_MIN, SM_MAX = 0.08, 0.18         # Nominal CG static margin
SM_AFT_MIN = 0.06                   # Minimum static margin at X_CG_AFT
CL_TOL = 0.03                       # |CL - CL_target| at alpha = 0 deg
CM_TOL = 0.015                      # Tight zero-trim band at 37 m/s
CNB_MIN = 0.075                     # Coastal crosswind yaw stability [/rad]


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


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def apply_geometry(wing_inc, htail_chord, htail_inc, vtail_height=BASE_VTAIL_H, vtail_chord=BASE_VTAIL_C):
    """Load baseline .vsp3, apply 450 mm booms + one-piece HTail + refined mesh, strip subsurfaces."""
    if not Path(VSP_FILE).is_file():
        raise FileNotFoundError(f"Missing VSP file: {VSP_FILE}")

    vsp.ClearVSPModel()
    vsp.ReadVSPFile(VSP_FILE)

    all_geoms = set(vsp.FindGeoms())
    missing = LIFT_IDS - all_geoms
    if missing:
        raise RuntimeError(f"Expected Geom IDs {missing} not found in {VSP_FILE}. Found: {all_geoms}")

    vsp.SetGeomName(WING_ID,  "MainWing")
    vsp.SetGeomName(HTAIL_ID, "HTail")
    vsp.SetGeomName(VTAIL_ID, "VTail")

    # Strip any existing control subsurfaces so VSPAERO only runs the 7 base stability cases
    for gid in LIFT_IDS:
        for sid in list(vsp.GetSubSurfIDVec(gid)):
            vsp.DeleteSubSurf(gid, sid)

    # 1. 450 mm boom spacing & continuous one-piece HTail (-0.225 m -> +0.225 m)
    vsp.SetParmVal(BOOM_R_ID, "Y_Rel_Location", "XForm", +BOOM_HALF_SPACING)
    vsp.SetParmVal(BOOM_L_ID, "Y_Rel_Location", "XForm", -BOOM_HALF_SPACING)
    vsp.SetParmVal(VTAIL_ID,  "Y_Rel_Location", "XForm", +BOOM_HALF_SPACING)

    vsp.SetParmVal(HTAIL_ID, "Sym_Planar_Flag", "Sym", float(vsp.SYM_NONE))
    vsp.SetParmVal(HTAIL_ID, "Y_Rel_Location",  "XForm", -BOOM_HALF_SPACING)
    vsp.SetParmVal(HTAIL_ID, "Span",            "XSec_1", 2.0 * BOOM_HALF_SPACING)

    # 2. Incidences & tail dimensions (fuselage & wing planform untouched)
    vsp.SetParmVal(WING_ID,  "Y_Rel_Rotation", "XForm", float(wing_inc))
    vsp.SetParmVal(HTAIL_ID, "Y_Rel_Rotation", "XForm", float(htail_inc))
    vsp.SetParmVal(HTAIL_ID, "Root_Chord", "XSec_1", float(htail_chord))
    vsp.SetParmVal(HTAIL_ID, "Tip_Chord",  "XSec_1", float(htail_chord))
    vsp.SetParmVal(VTAIL_ID, "Span",       "XSec_1", float(vtail_height))
    vsp.SetParmVal(VTAIL_ID, "Root_Chord", "XSec_1", float(vtail_chord))
    vsp.SetParmVal(VTAIL_ID, "Tip_Chord",  "XSec_1", float(vtail_chord))

    # 3. Refined VLM mesh matching vsp_control_optimizer_2.py
    vsp.SetParmVal(WING_ID,  "SectTess_U", "XSec_1", 20.0)
    vsp.SetParmVal(HTAIL_ID, "SectTess_U", "XSec_1", 16.0)
    vsp.SetParmVal(VTAIL_ID, "SectTess_U", "XSec_1", 10.0)
    vsp.SetParmVal(HTAIL_ID, "Tess_W",     "Shape",  25.0)
    vsp.SetParmVal(VTAIL_ID, "Tess_W",     "Shape",  25.0)

    for gid in all_geoms:
        vsp.SetSetFlag(gid, LIFT_SET, gid in LIFT_IDS)

    vsp.Update()
    vsp.WriteVSPFile(str(WORK_VSP))


def evaluate_config(
    wing_inc, htail_chord, htail_inc,
    vtail_height=BASE_VTAIL_H, vtail_chord=BASE_VTAIL_C,
    debug=False, save_path=None,
):
    """Run ParasiteDrag (SET_ALL) + VSPAERO VLM stability (LIFT_SET) at alpha = 0 deg."""
    t0 = time.perf_counter()
    apply_geometry(wing_inc, htail_chord, htail_inc, vtail_height, vtail_chord)

    s_ref = float(vsp.GetParmVal(WING_ID, "TotalArea", "WingGeom"))
    b_ref = float(vsp.GetParmVal(WING_ID, "TotalSpan", "WingGeom"))
    c_ref = float(vsp.GetParmVal(WING_ID, "TotalChord", "WingGeom"))
    re_cref = RHO * V_DESIGN * c_ref / MU_AIR
    cl_target = MASS_KG * 9.81 / (0.5 * RHO * V_DESIGN**2 * s_ref)

    # 1. Parasite drag across all components (SI units)
    vsp.SetAnalysisInputDefaults("ParasiteDrag")
    _set_if_valid("ParasiteDrag", "LengthUnit", [vsp.LEN_M], vsp.SetIntAnalysisInput)
    _set_if_valid("ParasiteDrag", "VelocityUnit", [vsp.V_UNIT_M_S], vsp.SetIntAnalysisInput)
    _set_if_valid("ParasiteDrag", "Vinf", [V_DESIGN], vsp.SetDoubleAnalysisInput)
    _set_if_valid("ParasiteDrag", "Sref", [s_ref], vsp.SetDoubleAnalysisInput)
    _set_if_valid("ParasiteDrag", "GeomSet", [vsp.SET_ALL], vsp.SetIntAnalysisInput)
    pd_rid = vsp.ExecAnalysis("ParasiteDrag")
    cd0 = _get_scalar(pd_rid, ("Total_CD_Total", "Total_CD"))

    # 2. VSPAERO geometry prep on lifting surfaces only
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "GeomSet", [LIFT_SET])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")

    # 3. VSPAERO stability sweep (no CpSlice quad-tree, single-threaded for reliability)
    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
    vsp.SetIntAnalysisInput("VSPAEROSweep", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "GeomSet", [LIFT_SET])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "RefFlag", [0])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Sref", [s_ref])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "bref", [b_ref])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "cref", [c_ref])
    vsp.SetDoubleAnalysisInput("VSPAEROSweep", "Xcg", [X_CG])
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
    vsp.ExecAnalysis("VSPAEROSweep")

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
    cl_b = _get_scalar(stab_id, ("CMl_Beta",))
    sm = _get_scalar(stab_id, ("SM", "SMN"))
    x_np = _get_scalar(stab_id, ("X_np",))

    if not np.isfinite(sm) and np.isfinite(cl_a) and np.isfinite(cm_a) and abs(cl_a) > 1e-6:
        sm = -cm_a / cl_a
        x_np = X_CG + sm * c_ref

    sm_aft = float((x_np - X_CG_AFT) / c_ref) if np.isfinite(x_np) else np.nan
    elapsed = time.perf_counter() - t0
    if debug:
        print(f"Completed in {elapsed:.1f} s")

    return dict(
        wing_inc=wing_inc,
        htail_chord=htail_chord,
        htail_inc=htail_inc,
        vtail_height=vtail_height,
        vtail_chord=vtail_chord,
        boom_spacing=2.0 * BOOM_HALF_SPACING,
        s_ref=s_ref,
        c_ref=c_ref,
        x_cg=X_CG,
        v_design=V_DESIGN,
        cl_target=cl_target,
        CL=cl,
        CDi=cdi,
        CD0_parasite=cd0,
        CD_total=cd0 + cdi,
        D_over_q=(cd0 + cdi) * s_ref,
        CMy=cmy,
        CL_alpha=cl_a,
        CM_alpha=cm_a,
        CN_beta=cn_b,
        CL_beta=cl_b,
        SM=sm,
        SM_aft=sm_aft,
        X_np=x_np,
    )


def run_sweep(grid, out_path: Path, eval_fn):
    done = {tuple(r["key"]) for r in load_jsonl(out_path)}
    with out_path.open("a", encoding="utf-8") as f:
        for idx, key in enumerate(grid, 1):
            if key in done:
                continue
            print(f"[{idx}/{len(grid)}] Running {key} ...")
            res = eval_fn(*key)
            res["key"] = list(key)
            f.write(json.dumps(res) + "\n")
            f.flush()
    return load_jsonl(out_path)


def rank_longitudinal(rows):
    valid = [
        r for r in rows
        if np.isfinite(r["SM"]) and SM_MIN <= r["SM"] <= SM_MAX
        and np.isfinite(r.get("SM_aft", np.nan)) and r["SM_aft"] >= SM_AFT_MIN
        and abs(r["CL"] - r["cl_target"]) <= CL_TOL
        and abs(r["CMy"]) <= CM_TOL
    ]
    valid.sort(key=lambda r: r["CD_total"])
    return valid


def rank_directional(rows):
    valid = [
        r for r in rows
        if np.isfinite(r["CN_beta"]) and r["CN_beta"] >= CNB_MIN
        and np.isfinite(r["SM"]) and SM_MIN <= r["SM"] <= SM_MAX
        and np.isfinite(r.get("SM_aft", np.nan)) and r["SM_aft"] >= SM_AFT_MIN
    ]
    valid.sort(key=lambda r: r["CD_total"])
    return valid


def main():
    if STAGE == "check":
        res = evaluate_config(-1.5, 0.095, -1.25, BASE_VTAIL_H, BASE_VTAIL_C, debug=True)
        print(json.dumps(res, indent=2))
        return

    # --- STAGE 1: Longitudinal (wing incidence, H-tail chord, H-tail incidence) ---
    if STAGE in ("stage1", "both"):
        grid1 = list(itertools.product(WING_INC_DEGS, HTAIL_CHORDS, HTAIL_INC_DEGS))
        rows1 = run_sweep(grid1, STAGE1_JSONL, lambda wi, hc, hi: evaluate_config(wi, hc, hi))
        best1 = rank_longitudinal(rows1)
        print(f"\n=== Stage 1 feasible: {len(best1)}/{len(rows1)} ===")
        for r in best1[:5]:
            print(
                f"iw={r['wing_inc']:+5.2f}  ch={r['htail_chord']:.3f}  it={r['htail_inc']:+5.2f} | "
                f"CL={r['CL']:.3f} (tgt {r['cl_target']:.3f})  CMy={r['CMy']:+.4f}  "
                f"SM={100*r['SM']:4.1f}% (aft {100*r['SM_aft']:3.1f}%)  "
                f"CD={r['CD_total']:.5f}  D/q={r['D_over_q']:.5f}"
            )
    else:
        best1 = rank_longitudinal(load_jsonl(STAGE1_JSONL))

    if STAGE == "stage1" or not best1:
        if not best1:
            print("No Stage 1 configs met constraints—widen grid or relax CM_TOL / SM_AFT_MIN.")
        return

    win1 = best1[0]
    s1_sig = (win1["wing_inc"], win1["htail_chord"], win1["htail_inc"])

    # --- STAGE 2: Directional (V-tail height & chord keyed to Stage 1 winner) ---
    grid2 = [(*s1_sig, vh, vc) for vh, vc in itertools.product(VTAIL_HEIGHTS, VTAIL_CHORDS)]
    rows2 = run_sweep(
        grid2,
        STAGE2_JSONL,
        lambda wi, hc, hi, vh, vc: evaluate_config(wi, hc, hi, vh, vc),
    )
    rows2 = [r for r in rows2 if tuple(r["key"][:3]) == s1_sig]
    best2 = rank_directional(rows2)
    print(f"\n=== Stage 2 feasible: {len(best2)}/{len(rows2)} ===")
    for r in best2[:5]:
        print(
            f"hv={r['vtail_height']:.2f}  cv={r['vtail_chord']:.3f} | "
            f"CNb={r['CN_beta']:.4f}  CLb={r['CL_beta']:+.4f}  "
            f"SM={100*r['SM']:4.1f}%  CMy={r['CMy']:+.4f}  "
            f"CD={r['CD_total']:.5f}  D/q={r['D_over_q']:.5f}"
        )

    if best2:
        w = best2[0]
        evaluate_config(
            w["wing_inc"], w["htail_chord"], w["htail_inc"],
            w["vtail_height"], w["vtail_chord"],
            save_path=OUT_BEST_VSP,
        )
        print(f"\nSaved winning 450 mm tail model -> {OUT_BEST_VSP.resolve()}")
        print(
            "Copy into vsp_control_optimizer_2.py DEFAULT_TAIL:\n"
            f"DEFAULT_TAIL = dict(wing_inc={w['wing_inc']}, htail_chord={w['htail_chord']}, "
            f"htail_inc={w['htail_inc']}, vtail_height={w['vtail_height']}, vtail_chord={w['vtail_chord']})"
        )


if __name__ == "__main__":
    main()