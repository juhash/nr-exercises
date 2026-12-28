import numpy as np
import matplotlib.pyplot as plt

"""
Wave equation in spherical symmetry:
    d2phi/dt2 = d2phi/dr2 + (2/r) dphi/dr

With Phi = dphi/dr and Pi = dphi/dt, it becomes a first-order system:
    dphi/dt = Pi
    dPhi/dt = dPi/dr
    dPi/dt  = (1/r^2) d(r^2 Phi)/dr

Origin:      phi and Pi are even in r, Phi is odd
Outer edge:  Pi + Phi + phi/r = 0  (outgoing wave)
"""

# 1. Parameters

N = 200      # number of interior points
R = 10.0     # outer edge
T = 8.0      # final time (the shell crosses the centre near t = 5)
lam = 0.5    # dt / h
r0 = 5.0     # centre of the initial shell
sigma = 1.0  # width of the initial shell
sigma_KO = 0.0  # dissipation strength (0 = off, 0.1 = typical)


# 2. Grid: r_i = (i + 1/2) h, so no point falls on r = 0

G = 2        # ghost points at each end (derivatives use 1, dissipation uses 2)
h = R / N

r = (np.arange(-G, N + G) + 0.5) * h

first = G          # index of the first interior point, r = h/2
last = G + N - 1   # index of the last interior point,  r = R - h/2


# 3. Initial data: Gaussian shell at rest

def phi_0(r):
    # the second Gaussian makes phi even in r
    return np.exp(-(r - r0)**2 / sigma**2) + np.exp(-(r + r0)**2 / sigma**2)

def Phi_0(r):
    # dphi_0/dr
    return (-2 * (r - r0) / sigma**2 * np.exp(-(r - r0)**2 / sigma**2)
            - 2 * (r + r0) / sigma**2 * np.exp(-(r + r0)**2 / sigma**2))

# state: y[0] = phi, y[1] = Phi, y[2] = Pi
y = np.array([phi_0(r), Phi_0(r), np.zeros_like(r)])


# 4. Ghost points

def extrapolate(f):
    # quadratic extrapolation to the first outer ghost
    return 3 * f[last] - 3 * f[last - 1] + f[last - 2]

def fill_ghosts(y):
    # changes only the ghost values of y, in place
    phi, Phi, Pi = y

    # Origin: parity
    for j in range(G):
        phi[first - 1 - j] = phi[first + j]
        Phi[first - 1 - j] = -Phi[first + j]
        Pi[first - 1 - j] = Pi[first + j]

    # Outer edge: Phi comes last, because it depends on phi and Pi
    out = last + 1
    phi[out] = extrapolate(phi)
    Pi[out] = extrapolate(Pi)
    Phi[out] = -Pi[out] - phi[out] / r[out]


# 5. Spatial derivatives

def d_dr(f):
    # central difference
    df = np.zeros_like(f)

    for i in range(first, last + 1):
        df[i] = (f[i + 1] - f[i - 1]) / (2 * h)

    return df

def evans(Phi):
    # (1/r^2) d(r^2 Phi)/dr = 3 d(r^2 Phi)/d(r^3)
    # differencing in r^3 avoids the 2/r term, which is unstable at the origin
    div = np.zeros_like(Phi)

    for i in range(first, last + 1):
        div[i] = 3 * ((r[i + 1]**2 * Phi[i + 1] - r[i - 1]**2 * Phi[i - 1])
                      / (r[i + 1]**3 - r[i - 1]**3))

    return div


# 6. Kreiss-Oliger dissipation

def dissipation(f):
    # -(sigma_KO/16) h^3 d4f/dr4: damps grid-scale noise, and is O(h^3),
    # so the scheme stays second order
    Q = np.zeros_like(f)

    # skips the last two points, where the stencil would need outer ghosts
    for i in range(first, last - 1):
        Q[i] = -sigma_KO / (16 * h) * (f[i + 2] - 4 * f[i + 1] + 6 * f[i]
                                       - 4 * f[i - 1] + f[i - 2])

    return Q


# 7. Right-hand side

def rhs(y):
    # filling the ghosts here means every RK4 stage will get fresh ones
    fill_ghosts(y)
    phi, Phi, Pi = y

    dy = np.zeros_like(y)
    dy[0, first:last + 1] = Pi[first:last + 1]
    dy[1] = d_dr(Pi)
    dy[2] = evans(Phi)

    if sigma_KO > 0:
        dy[0] += dissipation(phi)
        dy[1] += dissipation(Phi)
        dy[2] += dissipation(Pi)

    return dy


# 8. RK4: advances any system dy/dt = rhs(y)

def rk4_step(y, dt):
    k1 = rhs(y)
    k2 = rhs(y + dt * k1 / 2)
    k3 = rhs(y + dt * k2 / 2)
    k4 = rhs(y + dt * k3)

    return y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


# 9. Time integration

n = int(np.ceil(T / (lam * h)))
dt = T / n   # lands exactly on t = T

times = [0.0]
history = [y.copy()]

for step in range(n):
    y = rk4_step(y, dt)
    times.append((step + 1) * dt)
    history.append(y.copy())

times = np.array(times)
history = np.array(history)   # shape (n + 1, 3, N + 4)


# 10. Exact solution, for a shell starting at rest

def phi_exact(t, r):
    return ((r - t) * phi_0(r - t) + (r + t) * phi_0(r + t)) / (2 * r)


# 11. Comparison with the exact solution

inside = slice(first, last + 1)   # leaves the ghosts out
ri = r[inside]

error = history[-1, 0, inside] - phi_exact(T, ri)
print(f"N = {N}, t = {T}")
print(f"  L2 error (weighted by r^2): {np.sqrt(h * np.sum(error**2 * ri**2)):.3e}")
print(f"  largest error:              {np.max(np.abs(error)):.3e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")

# r*phi, because each pulse of r*phi keeps its shape as it moves
for t, color in zip([0, 3, 8], ["#257de0", "#f47230", "#00b894"]):
    k = np.argmin(np.abs(times - t))   # closest stored time
    ax1.plot(ri, ri * history[k, 0, inside], color=color, lw=2, label=f"t = {times[k]:.1f}")
    ax1.plot(ri, ri * phi_exact(times[k], ri), "k:", lw=1.2)
ax1.plot([], [], "k:", lw=1.2, label="exact")
ax1.set_xlabel("r")
ax1.set_ylabel("r phi(t, r)")
ax1.set_title("Shell at three times")

ax2.plot(times, history[:, 0, first], color="#257de0", lw=2, label="numerical")
ax2.plot(times, phi_exact(times, r[first]), "k:", lw=1.2, label="exact")
ax2.set_xlabel("t")
ax2.set_ylabel("phi(t, h/2)")
ax2.set_title("Field at the first grid point")

for ax in (ax1, ax2):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

plt.show()
