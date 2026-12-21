#%%
"""Barebones coupled adiabatic pneumatic launcher model (twin tailboom pistons)."""
import numpy as np
import matplotlib.pyplot as plt

GAMMA = 1.4
R_AIR = 287.05
P_ATM = 101325.0
G = 9.81
CP = GAMMA * R_AIR / (GAMMA - 1.0)
R_CRIT = (2.0 / (GAMMA + 1.0)) ** (GAMMA / (GAMMA - 1.0))
CHOKED_K = np.sqrt(GAMMA / R_AIR) * (2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0)))


def orifice_mdot(p_up, t_up, p_dn, a_eff):
    """Isentropic compressible mass flow rate [kg/s] across an effective orifice area."""
    if p_up <= p_dn or p_up <= 0.0 or t_up <= 0.0 or a_eff <= 0.0:
        return 0.0
    r = p_dn / p_up
    if r <= R_CRIT:
        return a_eff * p_up * CHOKED_K / np.sqrt(t_up)
    term = max(0.0, r ** (2.0 / GAMMA) - r ** ((GAMMA + 1.0) / GAMMA))
    return a_eff * p_up * np.sqrt(2.0 * GAMMA / ((GAMMA - 1.0) * R_AIR * t_up) * term)


def simulate_launch(
    p_tank_bar=10.0,      # Initial tank gauge pressure [bar]
    v_tank_L=4.0,         # Shared plenum volume [L]
    bore_mm=20.0,         # Boom inner diameter [mm]
    n_booms=2,            # Number of active tailbooms
    stroke_m=1.0,         # Usable pneumatic stroke [m]
    orifice_mm=10.0,      # Equivalent valve/manifold orifice diameter [mm]
    cd=0.65,              # Discharge coefficient [-]
    t_valve_s=0.015,      # Valve opening ramp time [s] (0 = instantaneous)
    mass_kg=4.0,          # Aircraft mass [kg]
    angle_deg=15.0,       # Launch rail elevation [deg]
    f_seal_N=30.0,        # Total seal friction (all booms) [N]
    v_dead_L=0.10,        # Dead volume in rods/hoses/endcaps [L]
    t0_K=288.15,          # Air temperature [K]
    dt=1e-4,              # Integration step [s]
    t_max=0.5,            # Cutoff time [s]
):
    a_tot = n_booms * np.pi * (bore_mm * 1e-3 / 2.0) ** 2
    a_eff_max = cd * np.pi * (orifice_mm * 1e-3 / 2.0) ** 2
    v_tank = v_tank_L * 1e-3
    v_dead = v_dead_L * 1e-3
    sin_th = np.sin(np.deg2rad(angle_deg))

    p_t0 = P_ATM + p_tank_bar * 1e5
    m_t0 = p_t0 * v_tank / (R_AIR * t0_K)

    # State vector: [x (m), v (m/s), m_tank (kg), U_cyl (J)]
    y = np.array([0.0, 0.0, m_t0, P_ATM * v_dead / (GAMMA - 1.0)], dtype=float)

    def deriv(time, state):
        x, v, m_t, u_c = state
        v_c = v_dead + a_tot * x
        p_c = (GAMMA - 1.0) * u_c / v_c

        ratio = max(m_t / m_t0, 1e-9)
        p_t = p_t0 * ratio ** GAMMA
        t_t = t0_K * ratio ** (GAMMA - 1.0)

        valve_frac = 1.0 if t_valve_s <= 0.0 else min(1.0, time / t_valve_s)
        mdot = orifice_mdot(p_t, t_t, p_c, a_eff_max * valve_frac)

        f_pneu = (p_c - P_ATM) * a_tot
        f_drag = 0.5 * 1.225 * v * abs(v) * 0.012
        f_net = f_pneu - mass_kg * G * sin_th - f_seal_N - f_drag
        acc = 0.0 if (x <= 0.0 and v <= 0.0 and f_net <= 0.0) else f_net / mass_kg

        du_c = mdot * CP * t_t - p_c * a_tot * v
        return np.array([v, acc, -mdot, du_c]), p_t, p_c, acc

    hist = []
    t = 0.0
    while y[0] < stroke_m and t < t_max:
        k1, p_t, p_c, acc = deriv(t, y)
        hist.append((t, y[0], y[1], acc / G, (p_t - P_ATM) / 1e5, (p_c - P_ATM) / 1e5))
        k2, _, _, _ = deriv(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3, _, _, _ = deriv(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4, _, _, _ = deriv(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt

    return np.array(hist)


if __name__ == "__main__":
    # Quick pressure sweep
    print(f"{'P_tank':>7} {'V_exit':>8} {'Peak g':>8} {'Time':>8} {'P_cyl_end':>10}")
    for p_bar in (8, 9, 10, 11, 12):
        h = simulate_launch(p_tank_bar=p_bar)
        print(f"{p_bar:5.1f} b {h[-1,2]:6.2f} m/s {h[:,3].max():6.1f} g "
              f"{h[-1,0]*1e3:6.1f} ms {h[-1,5]:7.1f} bar")

    # Plot baseline run (10 bar, 4 L tank, 10 mm equivalent orifice)
    h = simulate_launch(p_tank_bar=10.0)
    t_ms, x, v, a_g, p_t, p_c = h[:, 0] * 1e3, h[:, 1], h[:, 2], h[:, 3], h[:, 4], h[:, 5]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(t_ms, v, label="Velocity [m/s]")
    ax1.plot(t_ms, a_g, label="Acceleration [g]")
    ax1.set_ylabel("Velocity / Accel")
    ax1.set_title(f"Pneumatic Launch (10 bar, 4 L tank, 1.0 m stroke -> {v[-1]:.1f} m/s)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(t_ms, p_t, label="Tank pressure [bar g]")
    ax2.plot(t_ms, p_c, label="Boom pressure [bar g]")
    ax2.set_xlabel("Time [ms]")
    ax2.set_ylabel("Gauge Pressure [bar]")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    plt.show()