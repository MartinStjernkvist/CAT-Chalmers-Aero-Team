#%%
import numpy as np
import matplotlib.pyplot as plt
import parameters_v5 as cfg
import prop_sizing_v5 as ps

D, P, motor = 13, 10, cfg.MOTORS["X3520 880"]
speeds = np.arange(14, 41, 1.0)

P_aero, P_elec = [], []

# Sweep airspeed to compare aerodynamic power (T*V) against electrical battery power.
for v in speeds:
    T = ps.drag(v)
    P_aero.append(T * v)
    RPM, torque = ps.prop_operating_point(D, P, v, T)
    P_elec.append(ps.motor_point(motor, RPM, torque)[2] if RPM is not None else np.nan)

P_elec = np.array(P_elec)

# Minimum P_elec gives max loiter endurance; minimum P_elec/V gives max range per Wh.
print("Best endurance (min power):", speeds[np.nanargmin(P_elec)], "m/s")
print("Best range (min energy/km):", speeds[np.nanargmin(P_elec / speeds)], "m/s")

plt.figure(figsize=(8,8))
plt.plot(speeds, P_aero, label="Aerodynamic power T·V")
plt.plot(speeds, P_elec, label="Electrical power (prop + motor)")
plt.xlabel("Airspeed [m/s]")
plt.ylabel("Power [W]")
plt.legend()
plt.grid()
plt.show()