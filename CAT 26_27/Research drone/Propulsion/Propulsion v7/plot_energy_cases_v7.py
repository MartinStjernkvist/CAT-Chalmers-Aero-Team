#%%
"""Mission energy across multiple wind and payload cases for 1 and 2 motors."""
import copy
import numpy as np
import matplotlib.pyplot as plt
import parameters_v7 as cfg
import prop_sizing_v7 as ps

FONT_SIZE = 12

# Optional per-architecture overrides; None falls back to cfg.SHOW_CONFIG or auto-recommended
CONFIGS = {
    1: cfg.SHOW_CONFIG,
    2: None,
}

# CASES = {
#     "Calm air\n(0 m/s)":                    dict(wind=0),
#     "Moderate wind\n(+8 m/s home)":         dict(wind=8),
#     "Headwind out\n(-15 m/s)":              dict(wind=-15),
#     "Headwind home\n(+15 m/s)":             dict(wind=15),
# }
CASES = {
    "Calm air\n(0 m/s)":             dict(wind=0,   delta_m=0.0),
    "Moderate wind\n(+8 m/s home)":  dict(wind=8,   delta_m=0.0),
    "Headwind out\n(-15 m/s, +1P)":  dict(wind=-15, delta_m=0.45),  # e.g. extra parallel cells + wiring
    "Headwind home\n(+15 m/s, +1P)": dict(wind=15,  delta_m=0.45),
}


def mission_energy(config, case, m, n_motors):
    """Compute total mission Wh for a wind/mass scenario; returns NaN if limits fail."""
    spec = {"wind": case} if isinstance(case, (int, float)) else case
    v_wind_out = spec.get("wind_out", spec.get("wind", 0))
    v_wind_home = spec.get("wind_home", spec.get("wind", 0))

    phases = copy.deepcopy(cfg.PHASES)
    if "loiter_min" in spec:
        for p in phases:
            if p["name"] == "loiter":
                p["duration"] = spec["loiter_min"] * 60

    # D, P, motor = config
    # if v_wind_out == v_wind_home:
    #     points = ps.evaluate_prop(D, P, m=m, n_motors=n_motors, v_wind=v_wind_out, phases=phases)
    # else:
    #     pts_out = ps.evaluate_prop(D, P, m=m, n_motors=n_motors, v_wind=v_wind_out, phases=phases)
    #     pts_home = ps.evaluate_prop(D, P, m=m, n_motors=n_motors, v_wind=v_wind_home, phases=phases)
    #     if pts_out is None or pts_home is None:
    #         return np.nan
    #     points = {
    #         p["name"]: (pts_home[p["name"]] if p.get("leg") == "home" else pts_out[p["name"]])
    #         for p in phases
    #     }

    # if points is None:
    #     return np.nan
    # res = ps.evaluate(D, P, motor, points, m=m, n_motors=n_motors)
    # blocked = ("throttle", "current", "cells")
    # return np.nan if any(any(b in f for b in blocked) for f in res["failures"]) else res["energy"]
    
    m_case = m + spec.get("delta_m", 0.0)
    D, P, motor = config
    if v_wind_out == v_wind_home:
        points = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors, v_wind=v_wind_out, phases=phases)
    else:
        pts_out = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors, v_wind=v_wind_out, phases=phases)
        pts_home = ps.evaluate_prop(D, P, m=m_case, n_motors=n_motors, v_wind=v_wind_home, phases=phases)
        if pts_out is None or pts_home is None:
            return np.nan
        points = {
            p["name"]: (pts_home[p["name"]] if p.get("leg") == "home" else pts_out[p["name"]])
            for p in phases
        }

    if points is None:
        return np.nan
    res = ps.evaluate(D, P, motor, points, m=m_case, n_motors=n_motors)
    blocked = ("throttle", "current", "cells", "voltage", "rpm")
    return np.nan if any(any(b in f for b in blocked) for f in res["failures"]) else res["energy"]

def main():
    """Evaluate nominal and perturbed scenarios for 1- and 2-motor setups and plot."""
    plt.rcParams.update({"font.size": FONT_SIZE})
    usable = cfg.E_PACK * cfg.USABLE_BATT
    bars, labels = {}, {}

    for n in (1, 2):
        m = cfg.M
        config = CONFIGS.get(n) or ps.resolve_target_config(m=m, n_motors=n, v_wind=cfg.V_WIND)
        if config is None:
            print(f"No valid {n}-motor configuration found.")
            continue

        D, P, motor = config
        pts = ps.evaluate_prop(D, P, m=m, n_motors=n, v_wind=0)
        fails = ps.evaluate(D, P, motor, pts, m=m, n_motors=n)["failures"] if pts else ["unreachable thrust"]
        note = f" (fails: {', '.join(fails)})" if fails else ""
        labels[n] = f"{n} motor{'s' if n > 1 else ''}: {D:g}x{P:g} + {motor}, {m:.1f} kg{note}"

        bars[n] = [mission_energy(config, spec, m, n) for spec in CASES.values()]
        for case, e in zip(CASES, bars[n]):
            print(f"{labels[n]:<55} {case.replace(chr(10), ' '):<34} {e:6.0f} Wh")

    x = np.arange(len(CASES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 6))
    active_ns = list(bars.keys())
    for i, n in enumerate(active_ns):
        offset = (i - (len(active_ns) - 1) / 2) * width
        b = ax.bar(x + offset, bars[n], width, label=labels[n])
        ax.bar_label(b, fmt="%.0f", padding=3, fontsize=FONT_SIZE - 1)

    ax.axhline(cfg.E_PACK, color="black", linestyle="-", linewidth=1.2,
               label=f"Nominal capacity ({cfg.E_PACK:.0f} Wh)")
    ax.axhline(usable, color="red", linestyle="--", linewidth=1.2,
               label=f"Usable ({cfg.USABLE_BATT:.0%}: {usable:.0f} Wh)")

    dist_km = next(p["distance"] for p in cfg.PHASES if p.get("leg") == "out") / 1e3
    loiter_min = next(p["duration"] for p in cfg.PHASES if p["name"] == "loiter") / 60
    ax.set_xticks(x, list(CASES))
    ax.set_ylabel("Mission energy [Wh]")
    ax.set_title(f"Mission energy across scenarios: {dist_km:.0f} km out + {loiter_min:.0f} min loiter + return\n"
                 f"{cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P battery ({cfg.E_PACK:.0f} Wh nominal)")
    ymax = max(cfg.E_PACK, np.nanmax(list(bars.values()))) if bars else cfg.E_PACK
    vals = np.asarray(list(bars.values()), dtype=float)
    ymax = max(cfg.E_PACK, np.nanmax(vals)) if np.any(np.isfinite(vals)) else cfg.E_PACK
    ax.set_ylim(0, ymax * 1.25)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("energy_cases.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
