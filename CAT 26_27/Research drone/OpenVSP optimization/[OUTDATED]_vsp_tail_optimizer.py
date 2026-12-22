#%%
"""Two-stage OpenVSP tail & incidence sweep for twin-boom UAV (saves resumable JSONL)."""
import itertools
import json
from pathlib import Path
import numpy as np
import os, sys, struct

print("Python:", sys.version, f"({struct.calcsize('P') * 8}-bit)")
print("Executable:", sys.executable)

vsp_root = r"C:\Desktop\OpenVSP-3.40.0-win64-Python3.11\OpenVSP-3.40.0-win64"
os.add_dll_directory(vsp_root)
os.add_dll_directory(os.path.join(vsp_root, "python", "openvsp", "openvsp"))

import openvsp as vsp
print("Loaded:", vsp.GetVSPVersion())


# ==============================================================================
# CONFIGURATION — MATCHED TO YOUR .vsp3 FILE
# ==============================================================================
VSP_FILE = "c:\Desktop\OpenVSP CAT SSRS v2\.vsp3"        # Path to your .vsp3 file on disk
STAGE = "both"                      # "check" (1 run), "stage1", "stage2", or "both"

STAGE1_JSONL = Path("stage1_longitudinal.jsonl")
STAGE2_JSONL = Path("stage2_directional.jsonl")
OUT_BEST_VSP = Path("optimized_model.vsp3")

# Exact Geom IDs from your uploaded OpenVSP file
WING_ID = "ETATNEDZCJ"              # Main wing (2.0 m span, 0.22 m chord, E195)
HTAIL_ID = "CBXFOBPQMH"             # Horizontal tail (0.50 m span between booms)
VTAIL_ID = "JHFOIPCRZC"             # Twin vertical tails (Y = +-0.25 m, XZ sym)
LIFT_IDS = {WING_ID, HTAIL_ID, VTAIL_ID}
LIFT_SET = 3                        # Dedicated set for VSPAERO VLM (lifting surfaces only)

# Reference flight condition (fuselage straight at alpha = 0 deg)
# Choose 37-42 m/s to align fuselage for sprint, or ~28-32 m/s as a sprint/loiter compromise
V_DESIGN = 37.0                     # [m/s]
RHO = 1.225                         # [kg/m^3]
A_SOUND = 340.3                     # [m/s]
MU_AIR = 1.81e-5                    # [Pa*s]
MASS_KG = 4.0                       # [kg]
X_CG = 0.077                        # [m] ~30% MAC on 0.22 m wing (adjust to your real CG!)
NCPU = 4

# Stage 1 grid: 4 x 4 x 5 = 80 runs (~6-10 min with NCPU=4)
WING_INC_DEGS = [-2.0, -1.5, -1.0, -0.5]
HTAIL_CHORDS = [0.08, 0.10, 0.12, 0.14]
HTAIL_INC_DEGS = [-1.5, -1.0, -0.5, 0.0, 0.5]

# Stage 2 grid: 4 x 3 = 12 runs (~1-2 min)
VTAIL_HEIGHTS = [0.10, 0.13, 0.16, 0.19]
VTAIL_CHORDS = [0.09, 0.11, 0.13]

# Stability & trim acceptance bands
SM_MIN, SM_MAX = 0.08, 0.18
CL_TOL = 0.04
CM_TOL = 0.025                      # ~0.5 deg elevator trim equivalent
CNB_MIN = 0.060                     # Target directional stability [/rad]


# ==============================================================================
# HELPERS
# ==============================================================================
def _set_if_valid(analysis, name, val, setter):
    if name in vsp.GetAnalysisInputNames(analysis):
        setter(analysis, name, val)


def _get_first_scalar(rid, candidates):
    """Return first matching double result from a VSPAERO results container, else nan."""
    if not rid:
        return np.nan
    available = set(vsp.GetAllDataNames(rid))
    for name in candidates:
        if name in available:
            vals = vsp.GetDoubleResults(rid, name)
            if vals:
                return float(vals[0])
    return np.nan


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def apply_geometry(wing_inc, htail_chord, htail_inc, vtail_height=None, vtail_chord=None):
    """Load baseline .vsp3, apply parameters, and populate the lifting-surfaces set."""
    vsp.ClearVSPModel()
    vsp.ReadVSPFile(VSP_FILE)

    # Verify expected IDs exist
    all_geoms = set(vsp.FindGeoms())
    missing = LIFT_IDS - all_geoms
    if missing:
        raise RuntimeError(f"Expected Geom IDs {missing} not found in {VSP_FILE}. Found: {all_geoms}")

    # Wing & H-tail incidence (pitch about +Y: + = nose up, - = nose down)
    vsp.SetParmVal(WING_ID, "Y_Rel_Rotation", "XForm", float(wing_inc))
    vsp.SetParmVal(HTAIL_ID, "Y_Rel_Rotation", "XForm", float(htail_inc))

    # H-tail chord (DriverGroup is already Span / Root_Chord / Tip_Chord -> Span stays 0.25 m/side)
    vsp.SetParmVal(HTAIL_ID, "Root_Chord", "XSec_1", float(htail_chord))
    vsp.SetParmVal(HTAIL_ID, "Tip_Chord", "XSec_1", float(htail_chord))

    # Optional V-tail height & chord (DriverGroup is already Span / Root_Chord / Tip_Chord)
    if vtail_height is not None:
        vsp.SetParmVal(VTAIL_ID, "Span", "XSec_1", float(vtail_height))
    if vtail_chord is not None:
        vsp.SetParmVal(VTAIL_ID, "Root_Chord", "XSec_1", float(vtail_chord))
        vsp.SetParmVal(VTAIL_ID, "Tip_Chord", "XSec_1", float(vtail_chord))

    # Put only lifting surfaces in LIFT_SET so VLM doesn't create noisy fuselage/boom cruciforms
    for gid in all_geoms:
        vsp.SetSetFlag(gid, LIFT_SET, gid in LIFT_IDS)

    vsp.Update()


def evaluate_config(wing_inc, htail_chord, htail_inc, vtail_height=0.20, vtail_chord=0.15, debug=False):
    """Run ParasiteDrag (all geoms) + VSPAERO VLM w/ stability (lifting surfaces) at alpha = 0."""
    apply_geometry(wing_inc, htail_chord, htail_inc, vtail_height, vtail_chord)

    s_ref = float(vsp.GetParmVal(WING_ID, "TotalArea", "WingGeom"))
    b_ref = float(vsp.GetParmVal(WING_ID, "TotalSpan", "WingGeom"))
    c_ref = float(vsp.GetParmVal(WING_ID, "TotalChord", "WingGeom"))
    re_cref = RHO * V_DESIGN * c_ref / MU_AIR
    cl_target = MASS_KG * 9.81 / (0.5 * RHO * V_DESIGN**2 * s_ref)

    # 1. Parasite drag across ALL components (fuselage + wing + booms + tails) in SI units
    vsp.SetAnalysisInputDefaults("ParasiteDrag")
    _set_if_valid("ParasiteDrag", "LengthUnit", [vsp.LEN_M], vsp.SetIntAnalysisInput)
    _set_if_valid("ParasiteDrag", "VelocityUnit", [vsp.V_UNIT_M_S], vsp.SetIntAnalysisInput)
    _set_if_valid("ParasiteDrag", "Vinf", [V_DESIGN], vsp.SetDoubleAnalysisInput)
    _set_if_valid("ParasiteDrag", "Sref", [s_ref], vsp.SetDoubleAnalysisInput)
    _set_if_valid("ParasiteDrag", "GeomSet", [vsp.SET_ALL], vsp.SetIntAnalysisInput)
    pd_rid = vsp.ExecAnalysis("ParasiteDrag")
    cd0_total = _get_first_scalar(pd_rid, ("Total_CD_Total", "Total_CD"))

    # 2. VSPAERO geometry prep on LIFT_SET (wing + H-tail + twin V-tails)
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.SetIntAnalysisInput("VSPAEROComputeGeometry", "GeomSet", [LIFT_SET])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")

    # 3. VSPAERO sweep at alpha = 0 deg (fuselage straight) + stability derivatives
    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
    vsp.SetIntAnalysisInput("VSPAEROSweep", "AnalysisMethod", [vsp.VORTEX_LATTICE])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "GeomSet", [LIFT_SET])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "RefFlag", [0])  # 0 = manual Sref/bref/cref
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
    vsp.SetIntAnalysisInput("VSPAEROSweep", "NCPU", [NCPU])
    vsp.SetIntAnalysisInput("VSPAEROSweep", "WakeNumIter", [3])
    # Your OpenVSP build uses UnsteadyType for stability mode (fallback to StabilityType if older)
    _set_if_valid("VSPAEROSweep", "UnsteadyType", [vsp.STABILITY_DEFAULT], vsp.SetIntAnalysisInput)
    _set_if_valid("VSPAEROSweep", "StabilityType", [vsp.STABILITY_DEFAULT], vsp.SetIntAnalysisInput)
    vsp.ExecAnalysis("VSPAEROSweep")

    polar_id = vsp.FindResultsID("VSPAERO_Polar", 0)
    stab_id = vsp.FindResultsID("VSPAERO_Stab", 0)
    hist_id = vsp.FindResultsID("VSPAERO_History", 0)

    if debug:
        print("All result names:", vsp.GetAllResultsNames())
        print("VSPAERO_History keys:", vsp.GetAllDataNames(hist_id) if hist_id else None)

    cl = _get_first_scalar(stab_id, ("Base_Aero_CL", "CL_Total"))
    cmy = _get_first_scalar(stab_id, ("Base_Aero_CMm", "Base_Aero_CMy"))

    # Prefer converged inviscid CDi from base wake history so skin friction isn't double-counted
    cdi = np.nan
    if hist_id and "CDi" in vsp.GetAllDataNames(hist_id):
        cdi_hist = vsp.GetDoubleResults(hist_id, "CDi")
        if cdi_hist:
            cdi = float(cdi_hist[-1])
    if not np.isfinite(cdi):
        cdi = _get_first_scalar(stab_id, ("Base_Aero_CD",))

    cl_a = _get_first_scalar(stab_id, ("CL_Alpha",))
    cm_a = _get_first_scalar(stab_id, ("CMm_Alpha", "CMy_Alpha"))
    cn_b = _get_first_scalar(stab_id, ("CMn_Beta",))  # Stability-axis yaw (+ = stable)
    sm = _get_first_scalar(stab_id, ("SM", "SMN"))
    x_np = _get_first_scalar(stab_id, ("X_np",))

    if debug:
        print(f"Check CDi={cdi:.6f} vs Base_Aero_CD={_get_first_scalar(stab_id, ('Base_Aero_CD',)):.6f}")

    # Fallback: compute neutral point and static margin directly from CL_alpha & CM_alpha
    if not np.isfinite(sm) and np.isfinite(cl_a) and np.isfinite(cm_a) and abs(cl_a) > 1e-6:
        sm = -cm_a / cl_a
        x_np = X_CG + sm * c_ref

    return dict(
        wing_inc=wing_inc,
        htail_chord=htail_chord,
        htail_inc=htail_inc,
        vtail_height=vtail_height,
        vtail_chord=vtail_chord,
        s_ref=s_ref,
        c_ref=c_ref,
        x_cg=X_CG,
        v_design=V_DESIGN,
        cl_target=cl_target,
        CL=cl,
        CDi=cdi,
        CD0_parasite=cd0_total,
        CD_total=cd0_total + cdi,
        D_over_q=(cd0_total + cdi) * s_ref,
        CMy=cmy,
        CL_alpha=cl_a,
        CM_alpha=cm_a,
        CN_beta=cn_b,
        SM=sm,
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
    ]
    valid.sort(key=lambda r: r["CD_total"])
    return valid


def main():
    if STAGE == "check":
        res = evaluate_config(0.0, 0.15, -3.0, 0.20, 0.15, debug=True)
        print("\nBaseline check result:")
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
                f"iw={r['wing_inc']:+4.1f}  ch={r['htail_chord']:.3f}  it={r['htail_inc']:+4.1f} | "
                f"CL={r['CL']:.3f} (tgt {r['cl_target']:.3f})  CMy={r['CMy']:+.4f}  "
                f"SM={100*r['SM']:4.1f}%  CD={r['CD_total']:.5f}  D/q={r['D_over_q']:.5f}"
            )
    else:
        best1 = rank_longitudinal(load_jsonl(STAGE1_JSONL))

    if STAGE == "stage1" or not best1:
        if not best1:
            print("No Stage 1 configs met constraints—widen WING_INC_DEGS/HTAIL_INC_DEGS or adjust X_CG.")
        return

    win1 = best1[0]

    # --- STAGE 2: Directional (V-tail height & chord using Stage 1 winner) ---
    grid2 = list(itertools.product(VTAIL_HEIGHTS, VTAIL_CHORDS))
    rows2 = run_sweep(
        grid2,
        STAGE2_JSONL,
        lambda vh, vc: evaluate_config(win1["wing_inc"], win1["htail_chord"], win1["htail_inc"], vh, vc),
    )
    best2 = rank_directional(rows2)
    print(f"\n=== Stage 2 feasible: {len(best2)}/{len(rows2)} ===")
    for r in best2[:5]:
        print(
            f"hv={r['vtail_height']:.2f}  cv={r['vtail_chord']:.3f} | "
            f"CNb={r['CN_beta']:.4f}  SM={100*r['SM']:4.1f}%  CMy={r['CMy']:+.4f}  "
            f"CD={r['CD_total']:.5f}  D/q={r['D_over_q']:.5f}"
        )

    if best2:
        w = best2[0]
        apply_geometry(w["wing_inc"], w["htail_chord"], w["htail_inc"], w["vtail_height"], w["vtail_chord"])
        vsp.WriteVSPFile(str(OUT_BEST_VSP))
        print(f"\nSaved winning model to {OUT_BEST_VSP.resolve()}")


if __name__ == "__main__":
    main()