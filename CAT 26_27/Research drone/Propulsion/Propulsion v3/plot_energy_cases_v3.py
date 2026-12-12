#%%
# """Mission energy in calm air vs. wind for 1 and 2 motors compared with battery capacity."""
# import numpy as np
# import matplotlib.pyplot as plt
# import parameters_v3 as cfg
# import prop_sizing_v3 as ps

# WIND_SPEED = 15.0       # wind speed for the headwind-home case [m/s]
# TWIN_EXTRA_MASS = 0.2   # extra mass for 2nd motor, ESC, and wiring [kg]
# FONT_SIZE = 14

# # (diameter [in], pitch [in], motor name) or None to auto-pick via run_sizing()
# CONFIGS = {
#     1: (11, 10, "X3520 880"),
#     # 2: (10, 10, "AT2814 900"),
#     1: (13, 10, "X3520 880")
# }

# CASES = {
#     "Calm air\n(best case)": 0.0,
#     "Headwind home\n(worst case)": WIND_SPEED,
# }


# def mission_energy(config, wind, mass, n_motors):
#     """Mission energy [Wh] in the given wind, or NaN if throttle limits are exceeded."""
#     D, P, motor = config
#     points = ps.evaluate_prop(D, P, mass=mass, n_motors=n_motors, wind=wind)
#     if points is None:
#         return np.nan
#     res = ps.evaluate(D, P, motor, points, mass=mass, n_motors=n_motors)
#     return np.nan if any("throttle" in f for f in res["failures"]) else res["energy"]


# def main():
#     plt.rcParams.update({"font.size": FONT_SIZE})
#     usable = cfg.PACK_ENERGY * cfg.USABLE_FRACTION
#     bars, labels = {}, {}

#     for n in (1, 2):
#         mass = cfg.MASS + (TWIN_EXTRA_MASS if n == 2 else 0.0)
#         config = CONFIGS.get(n)
#         if config is None:
#             results, _, _, rec, _ = ps.run_sizing(mass=mass, n_motors=n, wind=cfg.WIND)
#             pick = rec or results[0]
#             config = (*map(float, pick["prop"].split("x")), pick["motor"])

#         D, P, motor = config
#         pts = ps.evaluate_prop(D, P, mass=mass, n_motors=n, wind=0.0)
#         fails = ps.evaluate(D, P, motor, pts, mass=mass, n_motors=n)["failures"] if pts else ["unreachable thrust"]
#         note = f" (fails: {', '.join(fails)})" if fails else ""
#         labels[n] = f"{n} motor{'s' if n > 1 else ''}: {D:g}x{P:g} + {motor}, {mass:.1f} kg{note}"

#         bars[n] = [mission_energy(config, w, mass, n) for w in CASES.values()]
#         for case, e in zip(CASES, bars[n]):
#             print(f"{labels[n]:<55} {case.splitlines()[0]:<18} {e:6.0f} Wh")

#     x = np.arange(len(CASES))
#     width = 0.36
#     fig, ax = plt.subplots(figsize=(10, 6))
#     for i, n in enumerate((1, 2)):
#         b = ax.bar(x + (i - 0.5) * width, bars[n], width, label=labels[n])
#         ax.bar_label(b, fmt="%.0f Wh", padding=3)

#     ax.axhline(cfg.PACK_ENERGY, color="black", linestyle="-", linewidth=1.2,
#                label=f"Nominal capacity ({cfg.PACK_ENERGY:.0f} Wh)")
#     ax.axhline(usable, color="red", linestyle="--", linewidth=1.2,
#                label=f"Usable ({cfg.USABLE_FRACTION:.0%}: {usable:.0f} Wh)")

#     dist_km = next(p["distance"] for p in cfg.PHASES if p.get("leg") == "out") / 1e3
#     loiter_min = next(p["duration"] for p in cfg.PHASES if p["name"] == "loiter") / 60
#     ax.set_xticks(x, list(CASES))
#     ax.set_ylabel("Mission energy [Wh]")
#     ax.set_title(f"Mission energy: {dist_km:.0f} km out + {loiter_min:.0f} min loiter + return\n"
#                  f"{WIND_SPEED:.0f} m/s wind, {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P battery")
#     ax.set_ylim(0, max(cfg.PACK_ENERGY, np.nanmax([bars[1], bars[2]])) * 1.22)
#     ax.legend(loc="upper left")
#     ax.grid(axis="y", alpha=0.3)
#     fig.tight_layout()
#     fig.savefig("energy_cases.png", dpi=200)
#     plt.show()


# if __name__ == "__main__":
#     main()

"""Mission energy across multiple wind and payload cases for 1 and 2 motors."""
import copy
import numpy as np
import matplotlib.pyplot as plt
import parameters_v3 as cfg
import prop_sizing_v3 as ps

TWIN_EXTRA_MASS = 0.2       # extra mass for 2nd motor, ESC, and wiring [kg]
FONT_SIZE = 12

# (diameter [in], pitch [in], motor name) or None to auto-pick via run_sizing()
# CONFIGS = {
#     # 1: (11, 10, "X3520 880"),
#     # 2: (10, 10, "AT2814 900"),
#     1: (13, 10, "X3520 880")
# }

# Each case can be a wind float [m/s] or a dict with optional keys:
#   wind [m/s] (+ = tailwind out / headwind home), wind_out, wind_home,
#   extra_mass [kg], loiter_min [min]
CASES = {
    "Calm air\n(0 m/s)":                    dict(wind=0.0),
    "Moderate wind\n(+8 m/s home)":         dict(wind=8.0),
    "Headwind out\n(-15 m/s)":              dict(wind=-15.0),
    "Headwind home\n(+15 m/s)":             dict(wind=15.0),
    "15 m/s headwind\n+ 0.5 kg payload":    dict(wind=15.0, extra_mass=0.5),
}


def mission_energy(config, case, base_mass, n_motors):
    """Mission energy [Wh] for a case spec, or NaN if thrust/throttle limits are exceeded."""
    spec = {"wind": case} if isinstance(case, (int, float)) else case
    mass = base_mass + spec.get("extra_mass", 0.0)
    wind_out = spec.get("wind_out", spec.get("wind", 0.0))
    wind_home = spec.get("wind_home", spec.get("wind", 0.0))

    orig_phases = cfg.PHASES
    try:
        if "loiter_min" in spec:
            cfg.PHASES = copy.deepcopy(orig_phases)
            for p in cfg.PHASES:
                if p["name"] == "loiter":
                    p["duration"] = spec["loiter_min"] * 60.0

        D, P, motor = config
        if wind_out == wind_home:
            points = ps.evaluate_prop(D, P, mass=mass, n_motors=n_motors, wind=wind_out)
        else:
            pts_out = ps.evaluate_prop(D, P, mass=mass, n_motors=n_motors, wind=wind_out)
            pts_home = ps.evaluate_prop(D, P, mass=mass, n_motors=n_motors, wind=wind_home)
            if pts_out is None or pts_home is None:
                return np.nan
            points = {
                p["name"]: (pts_home[p["name"]] if p.get("leg") == "home" else pts_out[p["name"]])
                for p in cfg.PHASES
            }

        if points is None:
            return np.nan
        res = ps.evaluate(D, P, motor, points, mass=mass, n_motors=n_motors)
        return np.nan if any("throttle" in f for f in res["failures"]) else res["energy"]
    finally:
        cfg.PHASES = orig_phases


def main():
    plt.rcParams.update({"font.size": FONT_SIZE})
    usable = cfg.PACK_ENERGY * cfg.USABLE_FRACTION
    bars, labels = {}, {}

    for n in (1, 2):
        mass = cfg.MASS + (TWIN_EXTRA_MASS if n == 2 else 0.0)
        config = CONFIGS.get(n)
        if config is None:
            results, _, _, rec, _ = ps.run_sizing(mass=mass, n_motors=n, wind=cfg.WIND)
            pick = rec or results[0]
            config = (*map(float, pick["prop"].split("x")), pick["motor"])

        D, P, motor = config
        pts = ps.evaluate_prop(D, P, mass=mass, n_motors=n, wind=0.0)
        fails = ps.evaluate(D, P, motor, pts, mass=mass, n_motors=n)["failures"] if pts else ["unreachable thrust"]
        note = f" (fails: {', '.join(fails)})" if fails else ""
        labels[n] = f"{n} motor{'s' if n > 1 else ''}: {D:g}x{P:g} + {motor}, {mass:.1f} kg{note}"

        bars[n] = [mission_energy(config, spec, mass, n) for spec in CASES.values()]
        for case, e in zip(CASES, bars[n]):
            print(f"{labels[n]:<55} {case.replace(chr(10), ' '):<34} {e:6.0f} Wh")

    x = np.arange(len(CASES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, n in enumerate((1, 2)):
        b = ax.bar(x + (i - 0.5) * width, bars[n], width, label=labels[n])
        ax.bar_label(b, fmt="%.0f", padding=3, fontsize=FONT_SIZE - 1)

    ax.axhline(cfg.PACK_ENERGY, color="black", linestyle="-", linewidth=1.2,
               label=f"Nominal capacity ({cfg.PACK_ENERGY:.0f} Wh)")
    ax.axhline(usable, color="red", linestyle="--", linewidth=1.2,
               label=f"Usable ({cfg.USABLE_FRACTION:.0%}: {usable:.0f} Wh)")

    dist_km = next(p["distance"] for p in cfg.PHASES if p.get("leg") == "out") / 1e3
    loiter_min = next(p["duration"] for p in cfg.PHASES if p["name"] == "loiter") / 60
    ax.set_xticks(x, list(CASES))
    ax.set_ylabel("Mission energy [Wh]")
    ax.set_title(f"Mission energy across scenarios: {dist_km:.0f} km out + {loiter_min:.0f} min loiter + return\n"
                 f"{cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P battery ({cfg.PACK_ENERGY:.0f} Wh nominal)")
    ax.set_ylim(0, max(cfg.PACK_ENERGY, np.nanmax([bars[1], bars[2]])) * 1.25)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("energy_cases.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()