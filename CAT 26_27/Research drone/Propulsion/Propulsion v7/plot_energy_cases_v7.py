#%%
"""Mission energy across multiple wind cases for 1 and 2 motors (plots failed missions too)."""
import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import parameters_v7 as cfg     # Match your actual filename on disk
import prop_sizing_v7 as ps     # Match your actual filename on disk

FONT_SIZE = 12

# Optional per-architecture overrides; None falls back to cfg.SHOW_CONFIG or auto-recommended
CONFIGS = {
    # 1: cfg.SHOW_CONFIG,
    # 2: None,
    # 1: (16, 17, "Scorpion SII-4025-520KV")
    1: (17, 18, "X4130 380")
}

CASES = {
    "Calm air\n(0 m/s)":      dict(wind=0),
    "10 m/s out\n(tw home)":  dict(wind=-10),
    "10 m/s out\n(0 m/s home)":  dict(wind_out=-10, wind_home=0),
    "10 m/s\nboth ways":      dict(wind_out=-10, wind_home=10),
    "15 m/s out\n(tw home)":  dict(wind=-15),
    "15 m/s\n(0 m/s home)":      dict(wind_out=-15, wind_home=0),
    "15 m/s\nboth ways":      dict(wind_out=-15, wind_home=15),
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


def mission_energy(config, spec, m, n_motors):
    """Return (energy_Wh, failures_list). Always returns finite Wh unless unreachable/voltage collapse."""
    v_wind_out = spec.get("wind_out", spec.get("wind", 0))
    v_wind_home = spec.get("wind_home", spec.get("wind", 0))

    phases = copy.deepcopy(cfg.PHASES)
    if "loiter_min" in spec:
        for p in phases:
            if p["name"] == "loiter":
                p["duration"] = spec["loiter_min"] * 60

    m_case = m + spec.get("delta_m", 0)
    D, P, motor = config
    # if v_wind_out == v_wind_home:
    #     points = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors, v_wind=v_wind_out, phases=phases)
    # else:
    #     pts_out = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors, v_wind=v_wind_out, phases=phases)
    #     pts_home = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors, v_wind=v_wind_home, phases=phases)
    #     if pts_out is None or pts_home is None:
    #         return np.nan, ["unreachable speed/thrust"]
    #     points = {
    #         p["name"]: (pts_home[p["name"]] if p.get("leg") == "home" else pts_out[p["name"]])
    #         for p in phases
    #     }
    
    if v_wind_out == v_wind_home:
            points = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors,
                                      v_wind=v_wind_out, phases=phases, reverse_wind=False)
    else:
        pts_out = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors,
                                    v_wind=v_wind_out, phases=phases, reverse_wind=False)
        pts_home = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors,
                                    v_wind=v_wind_home, phases=phases, reverse_wind=False)
        points = {
            p["name"]: (pts_home[p["name"]] if p.get("leg") == "home" else pts_out[p["name"]])
            for p in phases
        }

    if points is None:
        return np.nan, ["unreachable speed/thrust"]
    res = ps.evaluate(D, P, motor, points, m=m_case, n_motors=n_motors)
    return res["energy"], res["failures"]


def main():
    plt.rcParams.update({"font.size": FONT_SIZE})
    usable = cfg.E_PACK * cfg.USABLE_BATT
    energies, fail_lists, labels = {}, {}, {}

    if cfg.V_WIND == 0:
        print("Note: cfg.V_WIND == 0, so auto-selected configs are optimized for calm air.")

    for n in (1, 2):
        m = cfg.M
        config = CONFIGS.get(n) or ps.resolve_target_config(m=m, n_motors=n, v_wind=cfg.V_WIND)
        if config is None:
            print(f"No valid {n}-motor configuration found.")
            continue

        D, P, motor = config
        pts = ps.evaluate_prop(D, P, m=m, n_motors=n, v_wind=cfg.V_WIND)
        fails = ps.evaluate(D, P, motor, pts, m=m, n_motors=n)["failures"] if pts else ["unreachable"]
        note = f" (baseline fails: {', '.join(fails)})" if fails else ""
        labels[n] = f"{n} motor{'s' if n > 1 else ''}: {D:g}x{P:g} + {motor}{note}"

        out = [mission_energy(config, spec, m, n) for spec in CASES.values()]
        energies[n] = [e for e, _ in out]
        fail_lists[n] = [fl for _, fl in out]

        for case, e, fl in zip(CASES, energies[n], fail_lists[n]):
            e_str = f"{e:6.0f} Wh" if np.isfinite(e) else f"{'N/A':>9}"
            status = "OK" if not fl else f"FAIL: {', '.join(fl)}"
            print(f"{labels[n]:<50} {case.replace(chr(10), ' '):<28} {e_str} | {status}")

    if not energies:
        return

    all_vals = np.asarray(list(energies.values()), dtype=float)
    ymax = max(cfg.E_PACK, float(np.nanmax(all_vals[np.isfinite(all_vals)]))) if np.any(np.isfinite(all_vals)) else cfg.E_PACK

    x = np.arange(len(CASES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 6.2))
    active_ns = list(energies.keys())

    for i, n in enumerate(active_ns):
        offset = (i - (len(active_ns) - 1) / 2) * width
        plot_heights = [e if np.isfinite(e) else 0.0 for e in energies[n]]
        bars = ax.bar(x + offset, plot_heights, width, label=labels[n])

        for rect, e, fl in zip(bars, energies[n], fail_lists[n]):
            cx = rect.get_x() + rect.get_width() / 2
            if fl:
                rect.set_hatch("///")
                rect.set_edgecolor("red")
                rect.set_linewidth(1.5)
                tag = short_tags(fl)
                txt = f"{e:.0f}\n[{tag}]" if np.isfinite(e) else f"N/A\n[{tag}]"
                y_txt = (e if np.isfinite(e) else 0.0) + ymax * 0.015
                ax.text(cx, y_txt, txt, ha="center", va="bottom",
                        fontsize=FONT_SIZE - 3, color="darkred", fontweight="bold")
            else:
                ax.text(cx, e + ymax * 0.015, f"{e:.0f}", ha="center", va="bottom",
                        fontsize=FONT_SIZE - 1)

    ax.axhline(cfg.E_PACK, color="black", linestyle="-", linewidth=1.2,
               label=f"Nominal capacity ({cfg.E_PACK:.0f} Wh)")
    ax.axhline(usable, color="red", linestyle="--", linewidth=1.2,
               label=f"Usable ({cfg.USABLE_BATT:.0%}: {usable:.0f} Wh)")

    handles, leg_labels = ax.get_legend_handles_labels()
    if any(any(fl for fl in fls) for fls in fail_lists.values()):
        handles.append(Patch(facecolor="white", edgecolor="red", hatch="///", linewidth=1.5,
                             label="Hatched = fails limit (see console)"))
        leg_labels.append("Hatched = fails limit (see console)")

    dist_km = next(p["distance"] for p in cfg.PHASES if p.get("leg") == "out") / 1e3
    loiter_min = next(p["duration"] for p in cfg.PHASES if p["name"] == "loiter") / 60
    ax.set_xticks(x, list(CASES))
    ax.set_ylabel("Mission energy [Wh]")
    ax.set_title(f"Mission energy across wind cases: {dist_km:.0f} km out + {loiter_min:.0f} min loiter + return\n"
                 f"{cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P battery ({cfg.E_PACK:.0f} Wh nominal, {cfg.M:.1f} kg)")
    ax.set_ylim(0, ymax * 1.32)
    ax.legend(handles, leg_labels, loc="upper left", fontsize=FONT_SIZE - 2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("energy_cases.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()