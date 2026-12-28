import numpy as np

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
