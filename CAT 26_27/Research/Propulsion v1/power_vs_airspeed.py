#%%
import numpy as np
import matplotlib.pyplot as plt
import prop_sizing as ps

D, P, motor = 11, 9, ps.MOTORS["X3525 650"]     # the configuration to evaluate
speeds = np.arange(14, 41, 1.0)                  # airspeeds [m/s]

p_aero, p_elec = [], []
for V in speeds:
    T = ps.drag(V)                               # level flight: thrust = drag
    p_aero.append(T * V)                         # power needed to overcome drag [W]
    rpm = ps.rpm_for_thrust(D, P, V, T)
    torque = ps.propeller(D, P, rpm, V)[1]
    p_elec.append(ps.motor_point(motor, rpm, torque)[2])   # electrical power from battery [W]

p_elec = np.array(p_elec)
print("Best endurance (min power):", speeds[np.argmin(p_elec)], "m/s")
print("Best range (min energy per km):", speeds[np.argmin(p_elec / speeds)], "m/s")

plt.plot(speeds, p_aero, label="Aerodynamic power T·V")
plt.plot(speeds, p_elec, label="Electrical power (prop + motor)")
plt.xlabel("Airspeed [m/s]"); plt.ylabel("Power [W]"); plt.legend(); plt.grid(); plt.show()