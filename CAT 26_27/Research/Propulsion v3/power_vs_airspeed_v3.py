#%%
import numpy as np
import matplotlib.pyplot as plt
import parameters_v3 as cfg
import prop_sizing_v3 as ps

D, P, motor = 11, 9, cfg.MOTORS["X3525 650"]
speeds = np.arange(14, 41, 1.0)

p_aero, p_elec = [], []
for V in speeds:
    T = ps.drag(V)
    p_aero.append(T * V)
    rpm, torque = ps.prop_operating_point(D, P, V, T)
    p_elec.append(ps.motor_point(motor, rpm, torque)[2] if rpm is not None else np.nan)

p_elec = np.array(p_elec)
print("Best endurance (min power):", speeds[np.nanargmin(p_elec)], "m/s")
print("Best range (min energy/km):", speeds[np.nanargmin(p_elec / speeds)], "m/s")

plt.figure(figsize=(8,8))
plt.plot(speeds, p_aero, label="Aerodynamic power T·V")
plt.plot(speeds, p_elec, label="Electrical power (prop + motor)")
plt.xlabel("Airspeed [m/s]")
plt.ylabel("Power [W]")
plt.legend()
plt.grid()
plt.show()