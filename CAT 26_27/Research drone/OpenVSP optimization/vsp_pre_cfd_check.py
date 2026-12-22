#%%
"""Pre-CFD verification: alpha-polar, Oswald e fit, prop-on ActuatorDisk trim, and aero_summary.json."""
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
IN_VSP = Path("optimized_controls.vsp3")  # Output from vsp_control_optimizer.py
WORK_VSP = Path("work_pre_cfd.vsp3")
OUT_JSON = Path("aero_summary.json")
DEBUG = True  # Prints RotorDisk parms & confirms NumberOfRotors in .vspaero

WING_ID, HTAIL_ID, VTAIL_ID = "ETATNEDZCJ", "CBXFOBPQMH", "JHFOIPCRZC"
LIFT_IDS = {WING_ID, HTAIL_ID, VTAIL_ID}
LIFT_SET = 3

# Flight, mass & CG parameters
V_SPRINT, V_LOITER, V_LAUNCH = 37.0, 21.0, 14.0
V_REF_MISSION = 53.0     # Reference speed for equivalent CD0 export
D_OVER_Q_EXTRA = 0.0005  # [m^2] excrescence/interference allowance
RHO, A_SOUND, MU_AIR = 1.225, 340.3, 1.81e-5
MASS_KG = 4.0
X_CG_NOM, X_CG_FWD, X_CG_AFT = 0.077, 0.066, 0.088
ETA_CTRL = 0.80          # Viscous control effectiveness factor
NCPU = 1

# Alpha-polar settings (fuselage alpha sweep)
ALPHA_START, ALPHA_END, ALPHA_NPTS = -2.0, 10.0, 7  # -2, 0, 2, 4, 6, 8, 10 deg
WAKE_ITER = 5

# 15" pusher propeller ActuatorDisk settings (fuselage ends at X = 0.40 m)
PROP_DIAM = 0.381        # [m] 15 in
PROP_HUB_DIAM = 0.045    # [m] folding-prop spinner/yoke diameter
X_PROP, Z_PROP = 0.43, 0.0  # [m] disk station behind fuselage tailcone
RPM_SPRINT, ETA_P_SPRINT = 7500.0, 0.75
T_LAUNCH_N, RPM_LAUNCH, ETA_P_LAUNCH = 38.0, 6500.0, 0.62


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


def _get_vec(rid, candidates):
    avail = set(vsp.GetAllDataNames(rid)) if rid else set()
    for name in candidates:
        if name in avail:
            vals = list(vsp.GetDoubleResults(rid, name))
            if vals:
                return [float(x) for x in vals]
    return []


def _get_scalar(rid, candidates):
    vals = _get_vec(rid, candidates)
    return vals[0] if vals else np.nan


def _load_model(add_prop=False):
    if not IN_VSP.is_file():
        raise FileNotFoundError(f"Missing {IN_VSP} — run vsp_control_optimizer.py first.")
    vsp.ClearVSPModel()
    vsp.ReadVSPFile(str(IN_VSP))

    prop_id = None
    if add_prop:
        prop_id = vsp.AddGeom("PROP")
        vsp.SetGeomName(prop_id, "PusherProp")
        vsp.SetParmVal(prop_id, "PropMode", "Design", float(vsp.PROP_DISK))
        vsp.SetParmVal(prop_id, "Diameter", "Design", PROP_DIAM)
        vsp.SetParmVal(prop_id, "X_Rel_Location", "XForm", X_PROP)
        vsp.SetParmVal(prop_id, "Y_Rel_Location", "XForm", 0.0)
        vsp.SetParmVal(prop_id, "Z_Rel_Location", "XForm", Z_PROP)

    active = LIFT_IDS | ({prop_id} if prop_id else set())
    for gid in vsp.FindGeoms():
        vsp.SetSetFlag(gid, LIFT_SET, gid in active)

    vsp.Update()
    vsp.WriteVSPFile(str(WORK_VSP))

    s_ref = float(vsp.GetParmVal(WING_ID, "TotalArea", "WingGeom"))
    b_ref = float(vsp.GetParmVal(WING_ID, "TotalSpan", "WingGeom"))
    c_ref = float(vsp.GetParmVal(WING_ID, "TotalChord", "WingGeom"))
    return s_ref, b_ref, c_ref, prop_id


def _prop_coeffs(thrust_n, v_inf, rpm, eta_p):
    """Compute VSPAERO actuator-disk CT, CP from thrust, airspeed, RPM, and prop efficiency."""
    n = rpm / 60.0
    area = 0.25 * np.pi * PROP_DIAM**2
    v_i = 0.5 * (-v_inf + np.sqrt(v_inf**2 + 2.0 * thrust_n / (RHO * area)))
    p_ideal = thrust_n * (v_inf + v_i)
    p_shaft = max(p_ideal, thrust_n * v_inf / max(eta_p, 0.3))
    ct = thrust_n / (RHO * n**2 * PROP_DIAM**4)
    cp = p_shaft / (RHO * n**3 * PROP_DIAM**5)
    return float(ct), float(cp)


def _set_rotor_disk_parms(rpm, ct, cp, debug=False):
    """Locate OpenVSP 3.40 RotorDisk parms across containers and apply RPM/CT/CP."""
    targets = {
        "rpm": rpm, "rotorrpm": rpm,
        "ct": ct, "rotorct": ct,
        "cp": cp, "rotorcp": cp,
        "hubdiameter": PROP_HUB_DIAM, "hubdia": PROP_HUB_DIAM, "rotorhubdiameter": PROP_HUB_DIAM,
        "diameter": PROP_DIAM, "rotordiameter": PROP_DIAM,
        "autohubdiaflag": 0.0, "isused": 1.0,
    }
    matched, hits = set(), []
    for cid in vsp.FindContainers():
        cname = vsp.GetContainerName(cid)
        for pid in vsp.FindContainerParmIDs(cid):
            gname = vsp.GetParmGroupName(pid)
            pname = vsp.GetParmName(pid)
            if "rotor" in (cname + gname).lower() or "disk" in (cname + gname).lower():
                key = pname.lower()
                if key in targets:
                    vsp.SetParmVal(pid, float(targets[key]))
                    matched.add(key)
                hits.append((cname, gname, pname, round(vsp.GetParmVal(pid), 5)))
    vsp.Update()
    if debug:
        print("  RotorDisk parms:", hits)

    missing = [
        label for label, aliases in (
            ("RPM", {"rpm", "rotorrpm"}),
            ("CT",  {"ct", "rotorct"}),
            ("CP",  {"cp", "rotorcp"}),
        )
        if not (matched & aliases)
    ]
    if missing:
        raise RuntimeError(f"Failed to set RotorDisk parms {missing}; found: {hits}")
    return True


def _configure_elevator_group():
    vsp.AutoGroupVSPAEROControlSurfaces()
    for i in range(vsp.GetNumControlSurfaceGroups()):
        cs_names = list(vsp.GetActiveCSNameVec(i))
        joined = (vsp.GetVSPAEROControlGroupName(i) + " " + " ".join(cs_names)).lower()
        if "elev" in joined:
            vsp.SetVSPAEROControlGroupName("Elevator", i)
            vsp.Update()
            return i
    raise RuntimeError("Could not locate Elevator control surface group in VSPAERO.")


def _run_vspaero(s_ref, b_ref, c_ref, v_inf, a0, a1, n_alpha, stability=False, wake_iter=WAKE_ITER, rotor_cfg=None):
    vsp.SetAnalysisInputDefaults("VSPAEROComputeGeometry")
    _set_inputs("VSPAEROComputeGeometry", ints=[("AnalysisMethod", vsp.VORTEX_LATTICE), ("GeomSet", LIFT_SET)])
    vsp.ExecAnalysis("VSPAEROComputeGeometry")

    vsp.SetAnalysisInputDefaults("VSPAEROSweep")
    elev_idx = _configure_elevator_group() if stability else None

    use_disk = 1 if rotor_cfg is not None else 0
    settings_cid = vsp.FindContainer("VSPAEROSettings", 0)
    vsp.SetParmVal(settings_cid, "CpSliceFlag", "VSPAERO", 0.0)
    vsp.SetParmVal(settings_cid, "ActuatorDiskFlag", "VSPAERO", float(use_disk))
    if rotor_cfg is not None:
        _set_rotor_disk_parms(*rotor_cfg, debug=DEBUG)

    stab_flag = vsp.STABILITY_DEFAULT if stability else vsp.STABILITY_OFF
    _set_inputs(
        "VSPAEROSweep",
        ints=[
            ("AnalysisMethod", vsp.VORTEX_LATTICE), ("GeomSet", LIFT_SET), ("RefFlag", 0),
            ("AlphaNpts", n_alpha), ("BetaNpts", 1), ("MachNpts", 1), ("ReCrefNpts", 1),
            ("CpSliceFlag", 0), ("ActuatorDiskFlag", use_disk),
            ("NCPU", NCPU), ("WakeNumIter", wake_iter),
            ("UnsteadyType", stab_flag), ("StabilityType", stab_flag),
        ],
        doubles=[
            ("Sref", s_ref), ("bref", b_ref), ("cref", c_ref),
            ("Xcg", X_CG_NOM), ("Ycg", 0.0), ("Zcg", 0.0),
            ("AlphaStart", a0), ("AlphaEnd", a1), ("BetaStart", 0.0), ("BetaEnd", 0.0),
            ("MachStart", v_inf / A_SOUND), ("Vinf", v_inf), ("Rho", RHO),
            ("ReCref", RHO * v_inf * c_ref / MU_AIR),
        ],
    )
    vsp.ExecAnalysis("VSPAEROSweep")
    return elev_idx


def _extract_polar_point():
    """Read (CL, CDi, CMy, E) from a single-alpha STABILITY_OFF run."""
    pol_id = vsp.FindResultsID("VSPAERO_Polar", 0)
    hist_id = vsp.FindResultsID("VSPAERO_History", 0)
    cl = _get_scalar(pol_id, ("CL",)) if pol_id else (_get_vec(hist_id, ("CL",)) or [np.nan])[-1]
    cdi = _get_scalar(pol_id, ("CDi",)) if pol_id else (_get_vec(hist_id, ("CDi",)) or [np.nan])[-1]
    cmy = _get_scalar(pol_id, ("CMy", "CMm")) if pol_id else (_get_vec(hist_id, ("CMy",)) or [np.nan])[-1]
    e_val = _get_scalar(pol_id, ("E",)) if pol_id else (_get_vec(hist_id, ("E",)) or [np.nan])[-1]
    return cl, cdi, cmy, e_val


# ==============================================================================
# MAIN PRE-CFD CHECKS
# ==============================================================================
def main():
    t0 = time.perf_counter()

    # 1. Parasite drag + baseline stability (37 m/s, alpha = 0)
    s_ref, b_ref, c_ref, _ = _load_model(add_prop=False)
    ar = b_ref**2 / s_ref

    vsp.SetAnalysisInputDefaults("ParasiteDrag")
    _set_inputs(
        "ParasiteDrag",
        ints=[("LengthUnit", vsp.LEN_M), ("VelocityUnit", vsp.V_UNIT_M_S), ("GeomSet", vsp.SET_ALL)],
        doubles=[("Vinf", V_SPRINT), ("Sref", s_ref)],
    )
    cd0_37 = _get_scalar(vsp.ExecAnalysis("ParasiteDrag"), ("Total_CD_Total", "Total_CD"))

    _run_vspaero(s_ref, b_ref, c_ref, V_SPRINT, 0.0, 0.0, 1, stability=True, wake_iter=3)
    elev_idx = _run_vspaero(s_ref, b_ref, c_ref, V_SPRINT, 0.0, 0.0, 1, stability=True, wake_iter=3)
    stab_id = vsp.FindResultsID("VSPAERO_Stab", 0)
    sm = _get_scalar(stab_id, ("SM", "SMN"))
    x_np = _get_scalar(stab_id, ("X_np",))
    cn_b = _get_scalar(stab_id, ("CMn_Beta",))
    cl_b = _get_scalar(stab_id, ("CMl_Beta",))
    cl_a = _get_scalar(stab_id, ("CL_Alpha",))
    cm_a = _get_scalar(stab_id, ("CMm_Alpha", "CMy_Alpha"))
    cm_de = _get_scalar(
        stab_id,
        ("CMm_Elevator", f"CMm_ConGrp_{elev_idx + 1}", f"CMm_ConGrp_{elev_idx}", "CMy_Elevator"),
    )
    if not np.isfinite(cm_de):
        raise RuntimeError(f"Missing elevator pitch derivative for control group index {elev_idx}.")

    print(f"=== 1. Baseline Stability ({V_SPRINT:.0f} m/s) ===")
    print(
        f"Sref={s_ref:.3f} m^2  AR={ar:.2f}  CD0(37)={cd0_37:.5f}  "
        f"SM={100*sm:.1f}% (aft {100*(x_np-X_CG_AFT)/c_ref:.1f}%)  "
        f"CNb={cn_b:.4f}  CLb={cl_b:+.4f}  CMm_de={cm_de:+.3f}/rad"
    )

    # 2. Multi-alpha polar & Oswald e fit
    _load_model(add_prop=False)
    _run_vspaero(s_ref, b_ref, c_ref, V_SPRINT, ALPHA_START, ALPHA_END, ALPHA_NPTS, stability=False)
    pol_id = vsp.FindResultsID("VSPAERO_Polar", 0)
    alphas = np.array(_get_vec(pol_id, ("Alpha",)))
    cls = np.array(_get_vec(pol_id, ("CL",)))
    cdis = np.array(_get_vec(pol_id, ("CDi",)))
    cmys = np.array(_get_vec(pol_id, ("CMy", "CMm")))
    e_vsp = np.array(_get_vec(pol_id, ("E",)))

    # Fit quadratic CDi = a*CL^2 + b*CL + c over linear attached range (0 <= alpha <= 8 deg)
    mask = (alphas >= 0.0) & (alphas <= 8.0) & np.isfinite(cls) & np.isfinite(cdis)
    a_quad, b_quad, c_quad = np.polyfit(cls[mask], cdis[mask], 2)
    e_oswald_fit = float(1.0 / (np.pi * ar * a_quad))

    print(f"\n=== 2. Alpha Polar ({V_SPRINT:.0f} m/s, WakeIter={WAKE_ITER}) ===")
    print(f"{'Alpha':>6} {'CL':>7} {'CDi':>8} {'CDtot':>8} {'CMy':>8} {'dCm/da':>8} {'E_vsp':>7}")
    dcm_da = np.gradient(cmys, np.deg2rad(alphas))
    for al, cl_i, cdi_i, cm_i, slope_i, ev in zip(alphas, cls, cdis, cmys, dcm_da, e_vsp):
        print(f"{al:6.1f} {cl_i:7.3f} {cdi_i:8.5f} {cd0_37+cdi_i:8.5f} {cm_i:+8.4f} {slope_i:+8.3f} {ev:7.3f}")
    print(f"Fitted Oswald efficiency e = {e_oswald_fit:.3f}  (CDi = {a_quad:.5f}*CL^2 + {b_quad:+.5f}*CL + {c_quad:+.5f})")

    # Interpolate launch alpha and sprint/loiter metrics
    cl_sprint = MASS_KG * 9.81 / (0.5 * RHO * V_SPRINT**2 * s_ref)
    cl_loiter = MASS_KG * 9.81 / (0.5 * RHO * V_LOITER**2 * s_ref)
    cl_launch = MASS_KG * 9.81 / (0.5 * RHO * V_LAUNCH**2 * s_ref)
    alpha_launch = float(np.interp(cl_launch, cls, alphas))
    cdi_sprint = float(np.interp(cl_sprint, cls, cdis))
    cdi_loiter = float(np.interp(cl_loiter, cls, cdis))
    e_loiter_eff = float(cl_loiter**2 / (np.pi * ar * cdi_loiter))

    # 3. Prop-off vs. ActuatorDisk prop-on trim comparison (Sprint & Launch)
    t_sprint = 0.5 * RHO * V_SPRINT**2 * ((cd0_37 + cdi_sprint) * s_ref + D_OVER_Q_EXTRA)
    prop_cases = [
        ("Sprint", V_SPRINT, 0.0,          t_sprint,   RPM_SPRINT, ETA_P_SPRINT),
        ("Launch", V_LAUNCH, alpha_launch, T_LAUNCH_N, RPM_LAUNCH, ETA_P_LAUNCH),
    ]

    print("\n=== 3. Prop-Off vs. 15\" ActuatorDisk Prop-On Trim ===")
    prop_summary = {}
    for label, v_inf, alp, thrust, rpm, eta_p in prop_cases:
        _load_model(add_prop=False)
        _run_vspaero(s_ref, b_ref, c_ref, v_inf, alp, alp, 1, stability=False)
        cl_off, cdi_off, cm_off, _ = _extract_polar_point()

        ct, cp = _prop_coeffs(thrust, v_inf, rpm, eta_p)
        _load_model(add_prop=True)
        _run_vspaero(s_ref, b_ref, c_ref, v_inf, alp, alp, 1, stability=False, rotor_cfg=(rpm, ct, cp))
        cl_on, cdi_on, cm_on, _ = _extract_polar_point()

        if DEBUG:
            vspaero_txt = Path(f"{WORK_VSP.stem}_DegenGeom.vspaero")
            if vspaero_txt.exists():
                rotor_lines = [ln.strip() for ln in vspaero_txt.read_text().splitlines() if "Rotor" in ln or "Disk" in ln]
                print(f"  [{label}] .vspaero rotor lines:", rotor_lines)

        dcm = cm_on - cm_off
        de_shift = float(np.rad2deg(-dcm / (ETA_CTRL * cm_de))) if (np.isfinite(cm_de) and abs(cm_de) > 1e-6) else np.nan
        print(
            f"{label:6s} (V={v_inf:4.1f} m/s, a={alp:4.1f} deg, T={thrust:4.1f} N, CT={ct:.4f}): "
            f"dCL={cl_on-cl_off:+.4f}  dCMy={dcm:+.4f}  dElev_trim={de_shift:+.2f} deg"
        )
        prop_summary[label.lower()] = dict(
            V=v_inf, alpha_deg=alp, thrust_N=thrust, rpm=rpm, CT=ct, CP=cp,
            CL_off=cl_off, CL_on=cl_on, CMy_off=cm_off, CMy_on=cm_on, dElev_trim_deg=de_shift,
        )

    # 4. Export aero_summary.json for mission energy scripts
    cd0_53 = float(cd0_37 * (V_REF_MISSION / V_SPRINT) ** (-0.2))
    summary = dict(
        model=str(IN_VSP),
        s_ref=s_ref, b_ref=b_ref, c_ref=c_ref, AR=ar,
        V_sprint=V_SPRINT, V_ref_mission=V_REF_MISSION,
        CD0_at_37ms=cd0_37,
        CD0_equiv_53ms=cd0_53,
        D_over_q_parasitic_37ms=float(cd0_37 * s_ref),
        D_over_q_total_37ms=float((cd0_37 + cdi_sprint) * s_ref),
        D_over_q_total_37ms_with_extra=float((cd0_37 + cdi_sprint) * s_ref + D_OVER_Q_EXTRA),
        e_oswald_fit=e_oswald_fit,
        e_oswald_loiter_eff=e_loiter_eff,
        CL_alpha=cl_a, CM_alpha=cm_a, CMm_de=cm_de,
        SM_nom=sm, SM_aft=float((x_np - X_CG_AFT) / c_ref),
        CN_beta=cn_b, CL_beta=cl_b,
        alpha_launch_deg=alpha_launch,
        prop_effects=prop_summary,
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nExported {OUT_JSON.resolve()} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()