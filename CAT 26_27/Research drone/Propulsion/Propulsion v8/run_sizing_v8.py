#%%
import numpy as np
import parameters_v8 as cfg
import prop_sizing_v8 as ps

# Reference drag areas from OpenVSP screenshot (52 m/s) + D_OVER_Q_EXTRA
B0, C0, S0 = 2.8, 0.20, 0.56
F_WING0, F_H0, F_V0 = 0.0064, 0.0011, 0.0008
F_OTHER = 0.0015 + 2 * 0.0003 + 0.0008 + cfg.D_OVER_Q_EXTRA  # fuse + booms + excres + extra
DM_PER_M = 0.18   # Rough wing mass delta [kg/m of span] (set 0 to ignore)

TEST_PROP = (16, 18, "X4130 380")
V_WIND_SWEEP = -15
# V_WIND_SWEEP = 0

# In run_sizing.py
from dataclasses import replace
af0 = cfg.ACTIVE_AIRFRAME
print(f"{'b[m]':>5} {'c[m]':>5} {'S[m2]':>6} {'AR':>5} {'Vs':>5} {'D/q':>8} {'E[Wh]':>7} {'OK?'}")

for c in (0.16, 0.18, 0.20, 0.22):
    for b in np.arange(1.6, 2.81, 0.1):
        S = b * c
        m = af0.m + DM_PER_M * (b - B0)
        v_stall = np.sqrt(m * ps.g / (0.5 * ps.rho * S * af0.c_l_max))
        if v_stall > cfg.V_LAUNCH_EXIT / 1.15:
            continue

        f_wing = F_WING0 * (b / B0) * (c / C0) ** 0.8
        f_h = F_H0 * (S / S0) * (c / C0)
        f_v = F_V0 * (S / S0) * (b / B0)

        af = replace(
            cfg.ACTIVE_AIRFRAME,
            m=m, span=float(b), a_wing=float(S), mac=float(c),
            d_over_q=F_OTHER + f_wing + f_h + f_v,
        )
        pts = ps.evaluate_prop(*TEST_PROP[:2], airframe=af, v_wind=V_WIND_SWEEP)
        if pts is None:
            continue
        r = ps.evaluate(*TEST_PROP, pts, airframe=af)
        print(f"{b:5.2f} {c:5.2f} {S:6.3f} {b/c:5.1f} {v_stall:5.1f} "
              f"{af.d_over_q:8.5f} {r['energy']:7.1f} {'OK' if r['ok'] else ','.join(r['failures'])}")