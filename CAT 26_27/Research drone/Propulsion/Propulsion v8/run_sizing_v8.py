#%%
import numpy as np
import parameters_v8 as cfg
import prop_sizing_v8 as ps

from dataclasses import replace

# Component scaling law from v1 OpenVSP breakdown, normalized to ACTIVE_AIRFRAME
B_V1, C_V1, S_V1 = 2.8, 0.20, 0.56
F_WING_V1, F_H_V1, F_V_V1 = 0.0064, 0.0011, 0.0008
F_BODY_V1 = 0.0015 + 2 * 0.0003 + 0.0008  # fuse + booms + clean excres (no d_over_q_extra)
DM_PER_M = 0.18  # Rough wing mass delta [kg/m of span] (set 0 to ignore)

TEST_PROP = (16, 18, "X4130 380")
V_WIND_SWEEP = -15


def _raw_clean_f(b, c):
    S = b * c
    return (
        F_BODY_V1
        + F_WING_V1 * (b / B_V1) * (c / C_V1) ** 0.8
        + F_H_V1 * (S / S_V1) * (c / C_V1)
        + F_V_V1 * (S / S_V1) * (b / B_V1)
    )


af0 = cfg.ACTIVE_AIRFRAME
F_SCALE = af0.d_over_q / _raw_clean_f(af0.span, af0.mac)

print(f"{'b[m]':>5} {'c[m]':>5} {'S[m2]':>6} {'AR':>5} {'Vs':>5} {'D/q':>8} {'E[Wh]':>7} {'OK?'}")

for c in (0.16, 0.18, 0.20, 0.22):
    for b in np.arange(1.6, 2.81, 0.1):
        S = b * c
        m = af0.m + DM_PER_M * (b - af0.span)  # FIX: anchor mass delta to active airframe span
        v_stall = np.sqrt(m * ps.g / (0.5 * ps.rho * S * af0.c_l_max))
        if v_stall > cfg.V_LAUNCH_EXIT / 1.15:
            continue

        af = replace(
            af0,
            m=float(m),
            span=float(b),
            a_wing=float(S),
            mac=float(c),
            d_over_q=float(F_SCALE * _raw_clean_f(b, c)),
        )
        pts = ps.evaluate_prop(*TEST_PROP[:2], airframe=af, v_wind=V_WIND_SWEEP)
        if pts is None:
            continue
        r = ps.evaluate(*TEST_PROP, pts, airframe=af)
        print(f"{b:5.2f} {c:5.2f} {S:6.3f} {b/c:5.1f} {v_stall:5.1f} "
              f"{af.d_over_q + af.d_over_q_extra:8.5f} {r['energy']:7.1f} {'OK' if r['ok'] else ','.join(r['failures'])}")