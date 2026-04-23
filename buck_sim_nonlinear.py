"""
Buck Converter Simulation — 3×3 Augmented System
=================================================
Backward Euler + Newton-Raphson with nonlinear MOSFET (Shichman-Hodges)
and Shockley diode models.

The unknown vector at each time step is:

    z = [vC, iL, vB]^T                          (3 × 1)

The residual vector combines backward Euler + algebraic KCL:

    F(z) = | z1 - vC_k - (h/C)*(z2 - z1/RL)        |  (backward Euler: capacitor)
           | z2 - iL_k - (h/L)*(z3 - Rs*z2 - z1)  |  (backward Euler: inductor)
           | iQ(z3) + iD(z3) - z2                   |  (algebraic: KCL at node B)

The Jacobian matrix:

    J_F = | 1 + h/(C*RL)    -h/C         0            |
          |     h/L           1         -h/L           |
          |      0           -1     diQ/dvB + diD/dvB  |

All computations use numpy vector/matrix operations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════
#  Circuit Parameters
# ═══════════════════════════════════════════════════════════════
Vdc   = 12.0        # DC input voltage [V]
L     = 100e-6      # Inductor [H]
Rs    = 50e-3       # Inductor series (winding) resistance [Ohm]
C     = 47e-6       # Capacitor [F]
RL    = 10.0        # Load resistor [Ohm]

# MOSFET — Shichman-Hodges level-1
Vth   = 2.0         # Threshold voltage [V]
K_mos = 5.0         # Transconductance parameter [A/V^2]
VGH   = 22.0        # Gate-high voltage [V]

# Diode — Shockley
Is    = 1e-12       # Saturation current [A]
VT    = 26e-3       # Thermal voltage [V]

# PWM switching
fs    = 100e3       # Switching frequency [Hz]
Ts    = 1.0 / fs    # Switching period [s]
duty  = 0.5         # Duty ratio

# Simulation settings
T_end   = 10e-3     # Simulation time [s]
h       = 20e-9     # Fixed time step [s]
N       = int(T_end / h)
tol     = 1e-10     # Newton-Raphson convergence tolerance
max_nr  = 50        # Max Newton-Raphson iterations per step
dv_max  = 2.0       # Max vB correction per NR step [V]


# ═══════════════════════════════════════════════════════════════
#  Nonlinear Device Models
# ═══════════════════════════════════════════════════════════════

def gate_voltage(t):
    """PWM gate signal."""
    return VGH if (t % Ts) < duty * Ts else 0.0


def mosfet_model(vB, vG_val):
    """
    Shichman-Hodges MOSFET: drain at Vdc, source at node B.

    Returns:
        iQ     : drain current flowing into node B                [A]
        diQ_dvB: partial derivative d(iQ)/d(vB)                   [S]
                 (negative when conducting, since increasing vB
                  reduces both vGS and vDS)
    """
    vGS = vG_val - vB
    vDS = Vdc - vB

    if vGS <= Vth or vDS <= 0.0:
        return 0.0, 0.0

    if vDS < vGS - Vth:
        # Linear (triode) region
        iQ = K_mos * (2.0 * (vGS - Vth) * vDS - vDS**2)
    else:
        # Saturation region
        iQ = K_mos * (vGS - Vth)**2

    # d(iQ)/d(vB) = -2K(vGS - Vth)  [same for both conducting regions]
    diQ_dvB = -2.0 * K_mos * (vGS - Vth)

    return iQ, diQ_dvB


def diode_model(vB):
    """
    Shockley diode: anode at GND, cathode at node B.
    Forward-biased when vB < 0.

    Returns:
        iD     : diode current flowing into node B from ground    [A]
        diD_dvB: partial derivative d(iD)/d(vB)                   [S]
                 (negative when conducting)
    """
    exponent = min(-vB / VT, 500.0)
    exp_val  = np.exp(exponent)
    iD      = Is * (exp_val - 1.0)
    diD_dvB = -Is / VT * exp_val
    return iD, diD_dvB


# ═══════════════════════════════════════════════════════════════
#  Residual Vector and Jacobian Matrix
# ═══════════════════════════════════════════════════════════════

def assemble_residual(z, x_k, vG_val):
    """
    Assemble the 3×1 residual vector R(z).

    z   = [vC, iL, vB]^T   — unknowns at step k+1
    x_k = [vC_k, iL_k]^T   — known differential state at step k

    R = | z[0] - x_k[0] - (h/C)*(z[1] - z[0]/RL) |  backward Euler: dv_C/dt
        | z[1] - x_k[1] - (h/L)*(z[2] - z[0])     |  backward Euler: di_L/dt
        | iQ(z[2]) + iD(z[2]) - z[1]               |  algebraic: KCL at B
    """
    iQ, _ = mosfet_model(z[2], vG_val)
    iD, _ = diode_model(z[2])

    R = np.array([
        z[0] - x_k[0] - (h / C) * (z[1] - z[0] / RL),
        z[1] - x_k[1] - (h / L) * (z[2] - Rs * z[1] - z[0]),
        iQ + iD - z[1]
    ])
    return R


def assemble_jacobian(z, vG_val):
    """
    Assemble the 3×3 Jacobian matrix J_R = dR/dz.

    J_R = | 1 + h/(C*RL)    -h/C              0           |
          |     h/L        1 + h*Rs/L       -h/L          |
          |      0           -1      diQ/dvB + diD/dvB     |
    """
    _, diQ_dvB = mosfet_model(z[2], vG_val)
    _, diD_dvB = diode_model(z[2])

    # (3,3) entry: total conductance at node B
    g_total = diQ_dvB + diD_dvB

    # Regularise if both devices are near cutoff
    if abs(g_total) < 1e-6:
        g_total = -1e-6

    J_R = np.array([
        [1.0 + h / (C * RL),   -h / C,     0.0     ],
        [h / L,                  1.0 + h * Rs / L,  -h / L   ],
        [0.0,                   -1.0,       g_total  ]
    ])
    return J_R


# ═══════════════════════════════════════════════════════════════
#  Newton-Raphson Solver (one time step)
# ═══════════════════════════════════════════════════════════════

def newton_raphson_step(z, x_k, vG_val):
    """
    Solve R(z) = 0 using Newton-Raphson iteration.

    z     : initial guess [vC, iL, vB]^T  (3,) array
    x_k   : previous differential state [vC_k, iL_k]^T  (2,) array
    vG_val: gate voltage at t_{k+1}

    Returns:
        z        : converged solution (3,) array
        nr_iters : number of iterations used
    """
    for j in range(max_nr):
        # Step 1: Assemble residual vector R(z)
        R = assemble_residual(z, x_k, vG_val)

        # Step 2: Assemble Jacobian matrix J_R(z)
        J_R = assemble_jacobian(z, vG_val)

        # Step 3: Compute Δz = J_R⁻¹ · (-R)
        try:
            J_R_inv = np.linalg.inv(J_R)
        except np.linalg.LinAlgError:
            break
        dz = J_R_inv @ (-R)

        # Step 3a: Damped Newton — limit vB correction only
        if abs(dz[2]) > dv_max:
            dz[2] = np.sign(dz[2]) * dv_max

        # Step 4: Update the iterate  z ← z + Δz
        z = z + dz

        # Physical clamps
        z[2] = np.clip(z[2], -2.0, Vdc + 1.0)   # vB in range
        if z[1] < 0.0:
            z[1] = 0.0                             # iL ≥ 0 (CCM)

        # Step 5: Check convergence  ‖Δz‖∞ < ε
        if np.max(np.abs(dz)) < tol:
            return z, j + 1

    return z, max_nr


# ═══════════════════════════════════════════════════════════════
#  Main Simulation Loop
# ═══════════════════════════════════════════════════════════════

# Initial state: z = [vC, iL, vB]^T
z = np.array([0.0, 0.0, 0.0])

# Storage (downsampled)
ds = max(1, N // 60000)
t_store  = []
z_store  = []
nr_store = []

print(f"Running: {N} steps, h = {h*1e9:.0f} ns, T = {T_end*1e3:.1f} ms")

for k in range(N):
    t_new  = (k + 1) * h
    vG_val = gate_voltage(t_new)

    # Previous differential state
    x_k = z[:2].copy()     # [vC_k, iL_k]

    # Solve for z_{k+1} with Newton-Raphson
    z, nr_iters = newton_raphson_step(z.copy(), x_k, vG_val)

    # Store (downsampled)
    if k % ds == 0:
        t_store.append(t_new)
        z_store.append(z.copy())
        nr_store.append(nr_iters)

# Convert to arrays
t_arr  = np.array(t_store) * 1e3    # time [ms]
z_arr  = np.array(z_store)           # columns: [vC, iL, vB]
nr_arr = np.array(nr_store)

vC_arr = z_arr[:, 0]
iL_arr = z_arr[:, 1]
vB_arr = z_arr[:, 2]

# ── Summary ───────────────────────────────────────────────────
exp_vC = duty * Vdc
exp_iL = exp_vC / RL
print(f"Done. vC = {vC_arr[-1]:.4f} V (ideal {exp_vC:.1f} V), "
      f"iL = {iL_arr[-1]:.4f} A (ideal {exp_iL:.2f} A)")
print(f"NR iterations — max: {nr_arr.max()}, mean: {nr_arr.mean():.2f}, "
      f"converged: {100*np.mean(nr_arr < max_nr):.1f}%")


# ═══════════════════════════════════════════════════════════════
#  Plotting
# ═══════════════════════════════════════════════════════════════

plt.rcParams.update({
    'font.size': 9, 'font.family': 'serif', 'figure.dpi': 300,
    'axes.grid': True, 'grid.alpha': 0.3, 'lines.linewidth': 0.7,
})

# ── Figure 1: Transient response ──────────────────────────────
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)

ax1.plot(t_arr, vC_arr, 'b-')
ax1.axhline(exp_vC, color='r', ls='--', lw=0.6,
            label=rf'$\mathcal{{D}} V_{{\mathrm{{dc}}}} = {exp_vC:.0f}$ V')
ax1.set_ylabel(r'$v_C$ [V]')
ax1.set_title('Transient Response')
ax1.legend(fontsize=7, loc='lower right')

ax2.plot(t_arr, iL_arr, 'b-')
ax2.set_ylabel(r'$i_L$ [A]')
ax2.set_xlabel('Time [ms]')

fig1.tight_layout()
fig1.savefig('figs/buck_transient.pdf', bbox_inches='tight')

# ── Figure 2: Steady-state waveforms ──────────────────────────
t_zoom = (T_end - 3 * Ts) * 1e3
mask   = t_arr >= t_zoom

fig2, (ax3, ax4, ax5) = plt.subplots(3, 1, figsize=(3.5, 4.2), sharex=True)

ax3.plot(t_arr[mask], vC_arr[mask], 'b-')
ax3.set_ylabel(r'$v_C$ [V]')
ax3.set_title('Steady-State Waveforms (last 3 periods)')

ax4.plot(t_arr[mask], iL_arr[mask], 'b-')
ax4.set_ylabel(r'$i_L$ [A]')

ax5.plot(t_arr[mask], vB_arr[mask], 'b-')
ax5.set_ylabel(r'$v_B$ [V]')
ax5.set_xlabel('Time [ms]')

fig2.tight_layout()
fig2.savefig('figs/buck_steadystate.pdf', bbox_inches='tight')

# ── Figure 3: NR convergence histogram ────────────────────────
fig3, ax6 = plt.subplots(1, 1, figsize=(3.5, 2.0))

converged = nr_arr[nr_arr < max_nr]
if len(converged) > 0:
    mx   = int(min(converged.max(), 12))
    bins = np.arange(0.5, mx + 1.5, 1)
    ax6.hist(converged, bins=bins, color='steelblue', edgecolor='navy',
             linewidth=0.5, weights=np.ones(len(converged)) / len(nr_arr) * 100)

ax6.set_xlabel('Newton--Raphson iterations per step')
ax6.set_ylabel(r'Frequency [\%]')
ax6.set_title('Convergence Statistics')

fig3.tight_layout()
fig3.savefig('figs/buck_convergence.pdf', bbox_inches='tight')

plt.close('all')
print("All plots saved.")
