import numpy as np
import matplotlib.pyplot as plt

# buck converter

# circuit parameters
R = 10
rL = 50e-3
L = 100e-6
C = 47e-6
# switching frequency
fs = 100e3
# simulation step
dt = 20e-9
# simulation time
Tsim = 10e-3
# input voltage
us = 12.0
# output voltage
uo = 6.0

# initial condition
iL_val = 0
uC_val = 0
X = np.array([[iL_val], [uC_val]])

# duty cycle
D = uo / us

# generation of the saw waveform
t_arr = np.arange(0, Tsim + dt, dt)
sawt = 0.5 + 0.5 * (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * fs * t_arr - np.pi / 2))

# preallocate arrays
N = len(t_arr)
iL = np.zeros(N)
uC = np.zeros(N)
time = np.zeros(N)
D_graf = np.zeros(N)

# identity matrix
E = np.eye(2)

n = 0
# backward Euler method
for t in t_arr:
    A1 = np.array([[-rL / L, -1 / L],
                   [1 / C, -1 / (C * R)]])
    B1 = np.array([[1 / L, 0],
                   [0, 0]])

    A2 = np.array([[-rL / L, -1 / L],
                   [1 / C, -1 / (C * R)]])
    B2 = np.array([[0, 0],
                   [0, 0]])

    F1 = np.linalg.inv(E - dt * A1)
    G1 = F1 @ (dt * B1)

    F2 = np.linalg.inv(E - dt * A2)
    G2 = F2 @ (dt * B2)

    u = np.array([[us], [0]])

    if sawt[n] < D:
        X = F1 @ X + G1 @ u
    else:
        X = F2 @ X + G2 @ u

    iL[n] = X[0, 0]
    uC[n] = X[1, 0]
    time[n] = t
    D_graf[n] = D

    # if time[n] > Tsim / 2:
    #     R = 1

    n += 1

# ═══════════════════════════════════════════════════════════════
#  Plotting
# ═══════════════════════════════════════════════════════════════
plt.rcParams.update({
    'font.size': 9, 'font.family': 'serif', 'figure.dpi': 300,
    'axes.grid': True, 'grid.alpha': 0.3, 'lines.linewidth': 0.7,
})

time_ms = time * 1e3  # convert to ms

exp_vC = D * us  # expected steady-state capacitor voltage

# ── Figure 1: PWM sawtooth vs duty cycle (first 1 ms) ────────
fig1, ax1 = plt.subplots(1, 1, figsize=(3.5, 1.8))
ax1.plot(time_ms[:1000], sawt[:1000], 'b-', label='saw')
ax1.plot(time_ms[:1000], D_graf[:1000], 'r--', lw=0.6,
         label=rf'$\mathcal{{D}} = {D:.2f}$')
ax1.set_ylabel('Amplitude')
ax1.set_xlabel('Time [ms]')
ax1.set_title('PWM Sawtooth vs Duty Cycle')
ax1.legend(fontsize=7, loc='upper right')
fig1.tight_layout()
fig1.savefig('figs/buck_pwm_linear.pdf', bbox_inches='tight')

# ── Figure 2: Transient response ─────────────────────────────
fig2, (ax2, ax3) = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)

ax2.plot(time_ms, uC, 'b-')
ax2.axhline(exp_vC, color='r', ls='--', lw=0.6,
            label=rf'$\mathcal{{D}} V_{{\mathrm{{dc}}}} = {exp_vC:.0f}$ V')
ax2.set_ylabel(r'$v_C$ [V]')
ax2.set_title('Transient Response')
ax2.legend(fontsize=7, loc='lower right')

ax3.plot(time_ms, iL, 'b-')
ax3.set_ylabel(r'$i_L$ [A]')
ax3.set_xlabel('Time [ms]')

fig2.tight_layout()
fig2.savefig('figs/buck_transient_linear.pdf', bbox_inches='tight')

# ── Figure 3: Steady-state waveforms (3 periods before step) ─
Ts = 1 / fs
t_zoom = (Tsim / 2 - 3 * Ts) * 1e3
t_end_zoom = (Tsim / 2) * 1e3
mask = (time_ms >= t_zoom) & (time_ms <= t_end_zoom)

fig3, (ax4, ax5) = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)

ax4.plot(time_ms[mask], uC[mask], 'b-')
ax4.set_ylabel(r'$v_C$ [V]')
ax4.set_title('Steady-State Waveforms (last 3 periods before load step)')

ax5.plot(time_ms[mask], iL[mask], 'b-')
ax5.set_ylabel(r'$i_L$ [A]')
ax5.set_xlabel('Time [ms]')

fig3.tight_layout()
fig3.savefig('figs/buck_steadystate_linear.pdf', bbox_inches='tight')

plt.close('all')
print("All plots saved.")
