#%%
"""Compare nominal (20 °C) vs. cold coastal (1.5x cell DCIR) margins with capped sprint airspeed and ETA."""
import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import parameters_v8 as cfg
import prop_sizing_v8 as ps

FONT_SIZE = 12
CONFIG = (15, 16, "Scorpion SII-4025-520KV")
N_MOTORS = 1
SPRINT_V_AIR_CAP = 45   # [m/s] Set to None to force original 10-min ground speed
INCLUDE_CLIMB_IN_ETA = False  # True adds the 30 s (0.5 min) climb phase to ETA

SCENARIOS = {
    "Nominal (20 °C, 1.0x cell DCIR)":      dict(dcir_mult=1.0, v_air_cap=SPRINT_V_AIR_CAP),
    "Cold coastal (0–5 °C, 1.5x cell DCIR)": dict(dcir_mult=1.5, v_air_cap=SPRINT_V_AIR_CAP),
}

CASES = {
    "Calm air\n(0 m/s)":        dict(wind=0),
    "10 m/s out\n(tw home)":    dict(wind=-10),
    "10 m/s out\n(0 m/s home)": dict(wind_out=-10, wind_home=0),
    "10 m/s\nboth ways":        dict(wind_out=-10, wind_home=10),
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


def run_case(config, wind_spec, dcir_mult=1.0, v_air_cap=None):
    """Return (energy_Wh, sprint_Vair, sprint_Vgnd, eta_min, failures_list)."""
    v_wind_out = wind_spec.get("wind_out", wind_spec.get("wind", 0.0))
    v_wind_home = wind_spec.get("wind_home", wind_spec.get("wind", 0.0))

    phases = copy.deepcopy(cfg.PHASES)
    if v_air_cap is not None:
        for p in phases:
            if p["name"] == "sprint":
            # if p["name"] == "sprint" and v_wind_out < -10.0:
                p["min_ground"] = max(1.0, min(p["min_ground"], v_air_cap + v_wind_out))

    r_batt = (
        dcir_mult * cfg.R_SINGLE_CELL_OHM * cfg.CELLS_SERIES / cfg.CELLS_PARALLEL
        + cfg.R_BATT_WIRING_OHM
    )
    m = cfg.ACTIVE_AIRFRAME.m + wind_spec.get("delta_m", 0.0)
    D, P, motor = config

    points = ps.evaluate_prop(
        D, P, m=m, n_motors=N_MOTORS,
        v_wind=v_wind_out, v_wind_home=v_wind_home,
        phases=phases, reverse_wind=False,
    )
    if points is None:
        return np.nan, np.nan, np.nan, np.nan, ["unreachable speed/thrust"]

    res = ps.evaluate(D, P, motor, points, m=m, n_motors=N_MOTORS, r_batt=r_batt)
    sprint = res["phases"]["sprint"]
    eta_s = sprint["duration"] + (
        res["phases"]["climb"]["duration"] if INCLUDE_CLIMB_IN_ETA and "climb" in res["phases"] else 0.0
    )
    v_gnd = sprint["V"] + v_wind_out
    return res["energy"], sprint["V"], v_gnd, eta_s / 60.0, res["failures"]


def main():
    plt.rcParams.update({"font.size": FONT_SIZE})
    usable = cfg.E_PACK * cfg.USABLE_BATT
    D, P, motor = CONFIG
    energies, etas, fail_lists = {}, {}, {}

    for label, scen in SCENARIOS.items():
        out = [run_case(CONFIG, spec, **scen) for spec in CASES.values()]
        energies[label] = [e for e, _, _, _, _ in out]
        etas[label] = [t for _, _, _, t, _ in out]
        fail_lists[label] = [fl for _, _, _, _, fl in out]

        print(f"\n--- {label} ---")
        for case, (e, v_spr, v_gnd, t_eta, fl) in zip(CASES, out):
            e_str = f"{e:6.0f} Wh" if np.isfinite(e) else f"{'N/A':>9}"
            spr_str = (f"Va={v_spr:4.1f}, Vg={v_gnd:4.1f} m/s, ETA={t_eta:4.1f} min"
                       if np.isfinite(t_eta) else "unreachable")
            status = "OK" if not fl else f"FAIL: {', '.join(fl)}"
            print(f"{case.replace(chr(10), ' '):<26} {e_str} | {spr_str:<33} | {status}")

    all_e = np.asarray(list(energies.values()), dtype=float)
    ymax_e = max(cfg.E_PACK, float(np.nanmax(all_e[np.isfinite(all_e)]))) if np.any(np.isfinite(all_e)) else cfg.E_PACK

    all_t = np.asarray(list(etas.values()), dtype=float)
    ymax_t = max(cfg.SPRINT_DURATION, float(np.nanmax(all_t[np.isfinite(all_t)]))) if np.any(np.isfinite(all_t)) else cfg.SPRINT_DURATION

    x = np.arange(len(CASES))
    width = 0.36
    fig, (ax_e, ax_t) = plt.subplots(
        2, 1, figsize=(12, 8.0), sharex=True, gridspec_kw={"height_ratios": [3.0, 1.35]}
    )
    scen_names = list(SCENARIOS.keys())

    for i, label in enumerate(scen_names):
        offset = (i - (len(scen_names) - 1) / 2) * width
        e_heights = [e if np.isfinite(e) else 0.0 for e in energies[label]]
        t_heights = [t if np.isfinite(t) else 0.0 for t in etas[label]]

        bars_e = ax_e.bar(x + offset, e_heights, width, label=label)
        bars_t = ax_t.bar(x + offset, t_heights, width)

        for rect_e, rect_t, e, t, fl in zip(bars_e, bars_t, energies[label], etas[label], fail_lists[label]):
            cx = rect_e.get_x() + rect_e.get_width() / 2
            if fl:
                for rect in (rect_e, rect_t):
                    rect.set_hatch("///")
                    rect.set_edgecolor("red")
                    rect.set_linewidth(1.5)
                tag = short_tags(fl)
                txt_e = f"{e:.0f}\n[{tag}]" if np.isfinite(e) else f"N/A\n[{tag}]"
                ax_e.text(cx, (e if np.isfinite(e) else 0.0) + ymax_e * 0.015, txt_e,
                          ha="center", va="bottom", fontsize=FONT_SIZE - 3, color="darkred", fontweight="bold")
            else:
                ax_e.text(cx, e + ymax_e * 0.015, f"{e:.0f}", ha="center", va="bottom",
                          fontsize=FONT_SIZE - 1)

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
        handles.append(Patch(facecolor="white", edgecolor="red", hatch="///", linewidth=1.5,
                             label="Hatched = fails limit (see console)"))
        leg_labels.append("Hatched = fails limit (see console)")

    cap_txt = f"{SPRINT_V_AIR_CAP:.0f} m/s airspeed cap" if SPRINT_V_AIR_CAP else "uncapped sprint"
    ax_e.set_ylabel("Mission energy [Wh]")
    ax_e.set_title(f"Coastal margins ({D:g}x{P:g} + {motor}, {cap_txt})\n"
                   f"{cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P ({cfg.E_PACK:.0f} Wh nominal, {cfg.ACTIVE_AIRFRAME.m:.1f} kg)")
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
    fig.savefig("coastal_margins.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()