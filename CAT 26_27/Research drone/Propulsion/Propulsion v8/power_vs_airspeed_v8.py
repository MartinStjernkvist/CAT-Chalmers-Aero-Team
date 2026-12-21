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

af = cfg.ACTIVE_AIRFRAME
D, P, motor_name = target
motor = cfg.MOTORS[motor_name]
speeds = np.arange(14, int(cfg.V_OPT_MAX) + 1, 1)

T_total = ps.drag(speeds, airframe=af)
P_aero = T_total * speeds

P_elec = []
for v, T in zip(speeds, T_total):
    RPM, torque = ps.prop_operating_point(D, P, v, T / cfg.N_MOTORS)
    if RPM is None:
        P_elec.append(np.nan)
    else:
        pw = float(ps.power_breakdown(motor, RPM, torque)["power"])
        P_elec.append(pw if np.isfinite(pw) else np.nan)
P_elec = np.array(P_elec)

v_stall_margin = 1.15 * np.sqrt(af.m * ps.g / (0.5 * ps.rho * af.a_wing * af.c_l_max))

print(f"Configuration: {D:g}x{P:g} + {motor_name} ({cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P)")
if np.any(np.isfinite(P_elec)):
    print("Best level endurance (min power):", speeds[np.nanargmin(P_elec)], "m/s")
    print("Best range (min energy/km):", speeds[np.nanargmin(P_elec / speeds)], "m/s")
else:
    print("No reachable electrical operating points in speed sweep.")

plt.figure(figsize=(8, 6))
plt.plot(speeds, P_aero, label="Aerodynamic power T·V")
plt.plot(speeds, P_elec, label=f"Battery power ({D:g}x{P:g} + {motor_name})")
plt.axvline(v_stall_margin, color="gray", linestyle="--", label=f"1.15·V_stall ({v_stall_margin:.1f} m/s)")
plt.xlabel("Airspeed [m/s]")
plt.ylabel("Power [W]")
plt.title(f"Power vs. Airspeed ({af.m:.1f} kg, {cfg.CELLS_SERIES}S{cfg.CELLS_PARALLEL}P)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("power_vs_airspeed.png", dpi=200)
plt.show()