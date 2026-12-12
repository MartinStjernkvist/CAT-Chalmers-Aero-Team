#%%
"""
Mission energy in calm air and in wind, for one and two motors, compared with the battery capacity.

For each motor count the script takes a prop + motor (chosen by hand in CONFIGS, or the one prop_sizing.py
recommends for the WIND set there) and flies that same configuration through the wind cases below.
The wind handling (leg durations from ground speed, most efficient return airspeed) is done by prop_sizing.py.

Uses all inputs (mass, wing, battery, motors, ...) from prop_sizing.py. Run:  python plot_energy_cases.py
"""
import matplotlib.pyplot as plt
import numpy as np

import prop_sizing_v2 as ps
from parameters import *


def best_energy(config, wind):
    """Mission energy [Wh] and return airspeed of a fixed prop + motor in the given wind.
    NaN if the configuration breaks a throttle limit in that wind."""
    D, P, motor = config
    ps.WIND = wind
    points = ps.evaluate_prop(D, P)
    if points is None:
        return np.nan, np.nan
    r = ps.evaluate(D, P, motor, points)
    if any("throttle" in f for f in r["failures"]):
        return np.nan, np.nan
    return r["energy"], r["phases"]["return"]["V"]


def main():
    base_mass = ps.MASS
    usable = ps.PACK_ENERGY * ps.USABLE_FRACTION
    bars, labels = {}, {}

    for n in (1, 2):
        ps.N_MOTORS = n
        ps.MASS = base_mass + (TWIN_EXTRA_MASS if n == 2 else 0)
        ps.WIND = SIZING_WIND
        if CONFIGS.get(n):                          # chosen by hand
            config = CONFIGS[n]
            if config[2] not in ps.MOTORS:
                raise ValueError(f"Motor '{config[2]}' is not in MOTORS in prop_sizing.py")
            points = ps.evaluate_prop(config[0], config[1])
            check = ps.evaluate(config[0], config[1], config[2], points) if points else None
            fails = check["failures"] if check else ["cannot reach the required thrust"]
            note = f" (fails: {', '.join(fails)})" if fails else ""
            if fails:
                print(f"Note: {n} motor(s) {config[0]}x{config[1]} + {config[2]} breaks limits in calm air: "
                      + ", ".join(fails))
        else:                                       # recommended by prop_sizing.py
            results, feasible, _, recommended, _ = ps.run_sizing()
            pick = recommended or results[0]        # fall back to the lowest-energy option if none passes
            config = (float(pick["prop"].split("x")[0]), float(pick["prop"].split("x")[1]), pick["motor"])
            note = "" if recommended else " (NOT feasible)"
        prop_name = f"{config[0]:g}x{config[1]:g}"
        labels[n] = f"{n} motor{'s' if n > 1 else ''}: {prop_name} + {config[2]}, {ps.MASS:.1f} kg{note}"
        bars[n] = []
        for case, wind in CASES.items():
            e, v = best_energy(config, wind)
            bars[n].append(e)
            print(f"{labels[n]:<55} {case.splitlines()[0]:<20} {e:6.0f} Wh  (return at {v:.0f} m/s)")

    ps.MASS, ps.N_MOTORS, ps.WIND = base_mass, 1, SIZING_WIND

    # Figure
    x = np.arange(len(CASES))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for i, n in enumerate((1, 2)):
        b = ax.bar(x + (i - 0.5) * width, bars[n], width, label=labels[n])
        ax.bar_label(b, fmt="%.0f Wh", padding=3, fontsize=FONT_SIZE)
    ax.axhline(ps.PACK_ENERGY, color="black", linestyle="-", linewidth=1.2,
               label=f"Nominal battery capacity ({ps.PACK_ENERGY:.0f} Wh)")
    ax.axhline(usable, color="red", linestyle="--", linewidth=1.2,
               label=f"Usable, {ps.USABLE_FRACTION:.0%} of capacity ({usable:.0f} Wh)")
    ax.set_xticks(x, list(CASES))
    ax.set_ylabel("Mission energy [Wh]")
    ax.set_title(f"Mission energy, {DISTANCE / 1e3:.0f} km out + {T_LOITER / 60:.0f} min loiter + return\n"
                 f"{WIND} m/s wind, {ps.CELLS_SERIES}S{ps.CELLS_PARALLEL}P battery")
    ax.set_ylim(0, max(ps.PACK_ENERGY, np.nanmax([bars[1], bars[2]])) * 1.2)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("energy_cases.png", dpi=200)
    print("\nSaved energy_cases.png")
    plt.show()


if __name__ == "__main__":
    main()