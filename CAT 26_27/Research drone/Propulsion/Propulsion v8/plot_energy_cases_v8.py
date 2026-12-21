#%%
"""Mission energy & outbound ETA across wind cases for 1 and 2 motors (plots failed missions too)."""
import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import parameters_v8 as cfg     # Match your actual filename on disk
import prop_sizing_v8 as ps     # Match your actual filename on disk

FONT_SIZE = 11
SPRINT_V_AIR_CAP = 45        # [m/s] Set to None to enforce uncapped 10-min sprint
INCLUDE_CLIMB_IN_ETA = False    # True adds the 30 s (0.5 min) climb phase to ETA

# Optional per-architecture overrides; None falls back to cfg.SHOW_CONFIG or auto-recommended
CONFIGS = {
    # 1: cfg.SHOW_CONFIG,
    # 2: None,
    1: (15, 16, "Scorpion SII-4025-520KV")
}

CASES = {
    "Calm air\n(0 m/s)":        dict(wind=0),
    "10 m/s out\n(tw home)":    dict(wind=-10),
    "10 m/s out\n(0 m/s home)": dict(wind_out=-10, wind_home=0),
    "10 m/s\nboth ways":        dict(wind_out=-10, wind_home=10),
    "12.5 m/s out\n(tw home)":  dict(wind=-12.5),
    "12.5 m/s\n(0 m/s home)":   dict(wind_out=-12.5, wind_home=0),
    "12.5 m/s\nboth ways":      dict(wind_out=-12.5, wind_home=12.5),
    "15 m/s out\n(tw home)":    dict(wind=-15),
    "15 m/s\n(0 m/s home)":     dict(wind_out=-15, wind_home=0),
    "15 m/s\nboth ways":        dict(wind_out=-15, wind_home=15),
}

_FAIL_TAGS = (
    ("voltage collapse", "V"),
    ("usable battery",   "E"),
    ("battery current",  "Ib"),
    ("thermal current",  "Im"),
    ("burst current",    "Im"),
    ("motor current",    "Im"),
    ("throttle",         "Thr"),
    ("rail exit",        "Rail"),
    ("launch",           "Lnch"),
    ("max S cells",      "S"),
    ("rpm cap",          "RPM"),
    ("one motor out",    "OEI"),
    ("unreachable",      "Prop"),
)


def short_tags(failures):
    tags = []
    for f in failures:
        for key, tag in _FAIL_TAGS:
            if key in f and tag not in tags:
                tags.append(tag)
                break
    return ",".join(tags[:2]) + ("+" if len(tags) > 2 else "")


def build_phases(v_wind_out, loiter_min=None, v_air_cap=SPRINT_V_AIR_CAP):
    """Clone cfg.PHASES and apply optional loiter override and sprint airspeed cap."""
    phases = copy.deepcopy(cfg.PHASES)
    for p in phases:
        if loiter_min is not None and p["name"] == "loiter":
            p["duration"] = loiter_min * 60
        if v_air_cap is not None and p["name"] == "sprint":
            # Add `and v_wind_out < -10.0` to keep a strict 10-min sprint at 10 m/s headwind
            p["min_ground"] = max(1.0, min(p["min_ground"], v_air_cap + v_wind_out))
    return phases


def mission_energy(config, spec, m, n_motors):
    """Return (energy_Wh, sprint_Vair, sprint_Vgnd, eta_min, failures_list)."""
    v_wind_out = spec.get("wind_out", spec.get("wind", 0.0))
    v_wind_home = spec.get("wind_home", spec.get("wind", 0.0))
    phases = build_phases(v_wind_out, loiter_min=spec.get("loiter_min"))

    m_case = m + spec.get("delta_m", 0.0)
    D, P, motor = config
    points = ps.evaluate_prop(
        D, P, m=m_case, n_motors=n_motors,
        v_wind=v_wind_out, v_wind_home=v_wind_home,
        phases=phases, reverse_wind=False,
    )
    if points is None:
        return np.nan, np.nan, np.nan, np.nan, ["unreachable speed/thrust"]

    res = ps.evaluate(D, P, motor, points, m=m_case, n_motors=n_motors)
    sprint = res["phases"]["sprint"]
    eta_s = sprint["duration"] + (
        res["phases"]["climb"]["duration"] if INCLUDE_CLIMB_IN_ETA and "climb" in res["phases"] else 0.0
    )
    v_gnd = sprint["V"] + v_wind_out
    return res["energy"], sprint["V"], v_gnd, eta_s / 60.0, res["failures"]


def main():
    plt.rcParams.update({"font.size": FONT_SIZE})
    usable = cfg.E_PACK * cfg.USABLE_BATT
    energies, etas, fail_lists, labels = {}, {}, {}, {}

    if cfg.V_WIND == 0:
        print("Note: cfg.V_WIND == 0, so auto-selected configs are optimized for calm air.")

    baseline_phases = build_phases(cfg.V_WIND)
    for n in (1, 2):
        m = cfg.ACTIVE_AIRFRAME.m
        config = CONFIGS.get(n) or ps.resolve_target_config(
            m=m, n_motors=n, v_wind=cfg.V_WIND, phases=baseline_phases
        )
        if config is None:
            print(f"No valid {n}-motor configuration found.")
            continue

        D, P, motor = config
        pts = ps.evaluate_prop(D, P, m=m, n_motors=n, v_wind=cfg.V_WIND, phases=baseline_phases)
        fails = ps.evaluate(D, P, motor, pts, m=m, n_motors=n)["failures"] if pts else ["unreachable"]
        note = f" (baseline fails: {', '.join(fails)})" if fails else ""
        labels[n] = f"{n} motor{'s' if n > 1 else ''}: {D:g}x{P:g} + {motor}{note}"

        out = [mission_energy(config, spec, m, n) for spec in CASES.values()]
        energies[n] = [e for e, _, _, _, _ in out]
        etas[n] = [t for _, _, _, t, _ in out]
        fail_lists[n] = [fl for _, _, _, _, fl in out]

        print(f"\n--- {labels[n]} ---")
        for case, (e, v_spr, v_gnd, t_eta, fl) in zip(CASES, out):
            e_str = f"{e:6.0f} Wh" if np.isfinite(e) else f"{'N/A':>9}"
            eta_str = (f"Va={v_spr:4.1f}, Vg={v_gnd:4.1f} m/s, ETA={t_eta:4.1f} min"
                       if np.isfinite(t_eta) else "unreachable")
            status = "OK" if not fl else f"FAIL: {', '.join(fl)}"
            print(f"{case.replace(chr(10), ' '):<26} {e_str} | {eta_str:<33} | {status}")

    if not energies:
        return

    all_e = np.asarray(list(energies.values()), dtype=float)
    ymax_e = max(cfg.E_PACK, float(np.nanmax(all_e[np.isfinite(all_e)]))) if np.any(np.isfinite(all_e)) else cfg.E_PACK

    all_t = np.asarray(list(etas.values()), dtype=float)
    ymax_t = max(cfg.SPRINT_DURATION, float(np.nanmax(all_t[np.isfinite(all_t)]))) if np.any(np.isfinite(all_t)) else cfg.SPRINT_DURATION

    x = np.arange(len(CASES))
    width = 0.38
    fig, (ax_e, ax_t) = plt.subplots(
        2, 1, figsize=(14.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [3.0, 1.35]}
    )
    active_ns = list(energies.keys())

    for i, n in enumerate(active_ns):
        offset = (i - (len(active_ns) - 1) / 2) * width
        e_heights = [e if np.isfinite(e) else 0.0 for e in energies[n]]
        t_heights = [t if np.isfinite(t) else 0.0 for t in etas[n]]

        bars_e = ax_e.bar(x + offset, e_heights, width, label=labels[n])
        bars_t = ax_t.bar(x + offset, t_heights, width)

        for rect_e, rect_t, e, t, fl in zip(bars_e, bars_t, energies[n], etas[n], fail_lists[n]):
            cx = rect_e.get_x() + rect_e.get_width() / 2
            if fl:
                for rect in (rect_e, rect_t):
                    rect.set_hatch("///")
                    rect.set_edgecolor("red")
                    rect.set_linewidth(1.4)
                tag = short_tags(fl)
                txt_e = f"{e:.0f}\n[{tag}]" if np.isfinite(e) else f"N/A\n[{tag}]"
                ax_e.text(cx, (e if np.isfinite(e) else 0.0) + ymax_e * 0.015, txt_e,
                          ha="center", va="bottom", fontsize=FONT_SIZE - 3, color="darkred", fontweight="bold")
            else:
                ax_e.text(cx, e + ymax_e * 0.015, f"{e:.0f}", ha="center", va="bottom",
                          fontsize=FONT_SIZE - 2)

            txt_t = f"{t:.1f}" if np.isfinite(t) else "N/A"
            ax_t.text(cx, (t if np.isfinite(t) else 0.0) + ymax_t * 0.03, txt_t,
                      ha="center", va="bottom", fontsize=FONT_SIZE - 2,
                      color="darkred" if fl else "black")

    ax_e.axhline(cfg.E_PACK, color="black", linestyle="-", linewidth=1.2,
                 label=f"Nominal capacity ({cfg.E_PACK:.0f} Wh)")
    ax_e.axhline(usable, color="red", linestyle="--", linewidth=1.2,
                 label=f"Usable ({cfg.USABLE_BATT:.0%}: {usable:.0f} Wh)")

    handles, leg_labels = ax_e.get_legend_handles_labels()
    if any(any(fl for fl in fls) for fls in fail_lists.values()):
        handles.append(Patch(facecolor="white", edgecolor="red", hatch="///", linewidth=1.4,
                             label="Hatched = fails limit (see console)"))
        leg_labels.append("Hatched = fails limit (see console)")

    dist_km = next(p["distance"] for p in cfg.PHASES if p.get("leg") == "out") / 1e3
    loiter_min = next(p["duration"] for p in cfg.PHASES if p["name"] == "loiter") / 60
    cap_txt = f", {SPRINT_V_AIR_CAP:.0f} m/s airspeed cap" if SPRINT_V_AIR_CAP else ""
    ax_e.set_ylabel("Mission energy [Wh]")
    ax_e.set_title(
        f"Mission energy & ETA across wind cases: {dist_km:.0f} km out + {loiter_min:.0f} min loiter + return{cap_txt}\n"
        f"{cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P battery ({cfg.E_PACK:.0f} Wh nominal, {cfg.ACTIVE_AIRFRAME.m:.1f} kg)"
    )
    ax_e.set_ylim(0, ymax_e * 1.32)
    ax_e.legend(handles, leg_labels, loc="upper left", fontsize=FONT_SIZE - 2)
    ax_e.grid(axis="y", alpha=0.3)

    eta_target = cfg.SPRINT_DURATION + (0.5 if INCLUDE_CLIMB_IN_ETA else 0.0)
    ax_t.axhline(eta_target, color="black", linestyle="--", linewidth=1.1,
                 label=f"Target ETA ({eta_target:.1f} min)")
    ax_t.set_ylabel("Outbound ETA [min]")
    ax_t.set_xticks(x, list(CASES))
    ax_t.set_ylim(0, ymax_t * 1.30)
    ax_t.legend(loc="upper left", fontsize=FONT_SIZE - 2)
    ax_t.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig("energy_cases.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()