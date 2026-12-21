#%%
"""Compare aerodynamic power (T*V) vs. electrical battery power across airspeeds."""
import numpy as np
import matplotlib.pyplot as plt
import parameters_v8 as cfg
import prop_sizing_v8 as ps

# Use cfg.SHOW_CONFIG (or auto-recommended config) so all scripts share one baseline
target = ps.resolve_target_config()
if target is None:
    raise RuntimeError("No feasible motor/prop configuration found in parameters.")

D, P, motor_name = target
motor = cfg.MOTORS[motor_name]
speeds = np.arange(14, int(cfg.V_OPT_MAX) + 1, 1)

P_aero, P_elec = [], []

P_aero = ps.drag(speeds) * speeds
v_stall_margin = 1.15 * np.sqrt(cfg.M * ps.g / (0.5 * ps.rho * cfg.A_WING * cfg.C_L_MAX))

if np.any(np.isfinite(P_elec)):
    print("Best level endurance (min power):", speeds[np.nanargmin(P_elec)], "m/s")
    print("Best range (min energy/km):", speeds[np.nanargmin(P_elec / speeds)], "m/s")
else:
    print("No reachable electrical operating points in speed sweep.")

plt.axvline(v_stall_margin, color="gray", linestyle="--", label=f"1.15·V_stall ({v_stall_margin:.1f} m/s)")

P_elec = np.array(P_elec)

print(f"Configuration: {D:g}x{P:g} + {motor_name} ({cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P)")
print("Best level endurance (min power):", speeds[np.nanargmin(P_elec)], "m/s")
print("Best range (min energy/km):", speeds[np.nanargmin(P_elec / speeds)], "m/s")

plt.figure(figsize=(8, 6))
plt.plot(speeds, P_aero, label="Aerodynamic power T·V")
plt.plot(speeds, P_elec, label=f"Battery power ({D:g}x{P:g} + {motor_name})")
plt.xlabel("Airspeed [m/s]")
plt.ylabel("Power [W]")
plt.title(f"Power vs. Airspeed ({cfg.M:.1f} kg, {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("power_vs_airspeed.png", dpi=200)
plt.show()