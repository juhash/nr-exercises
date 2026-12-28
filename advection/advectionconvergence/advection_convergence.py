"""Shared helpers for the advection convergence studies."""

from dataclasses import dataclass
import math

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Run:
    x: np.ndarray
    t: np.ndarray
    u: np.ndarray
    dx: float


def exact_solution(x, t, c=1.0):
    """Exact solution for the sine initial condition used in advection.py."""
    return np.sin(2 * np.pi * (x - c * t))


def solve(N, T=1.0, c=1.0, cfl=0.1):
    """Solve periodic advection with centered differences and RK4."""
    if N < 3:
        raise ValueError("N must be at least 3.")
    if T <= 0:
        raise ValueError("T must be positive.")
    if cfl <= 0:
        raise ValueError("cfl must be positive.")

    dx = 1.0 / N
    steps_per_cell = max(1, math.ceil(T * abs(c) / cfl))
    n_steps = steps_per_cell * N
    dt = T / n_steps
    x = np.arange(N) * dx
    t = np.linspace(0.0, T, n_steps + 1)
    values = np.empty((n_steps + 1, N))
    values[0] = exact_solution(x, 0.0, c)

    def rhs(u):
        return -c * (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    for step in range(n_steps):
        u = values[step]
        k1 = rhs(u)
        k2 = rhs(u + dt * k1 / 2)
        k3 = rhs(u + dt * k2 / 2)
        k4 = rhs(u + dt * k3)
        values[step + 1] = u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    return Run(x=x, t=t, u=values, dx=dx)


def l2_norm(error, dx, axis=-1):
    """Approximate the continuous L2 norm with a grid sum."""
    return np.sqrt(np.sum(np.square(error), axis=axis) * dx)


def observed_order(coarse_error, fine_error, coarse_dx, fine_dx):
    """Estimate order from errors measured on two grid resolutions."""
    if coarse_error <= 0 or fine_error <= 0:
        raise ValueError("Errors must be positive to calculate an order.")
    return math.log(coarse_error / fine_error) / math.log(coarse_dx / fine_dx)


def self_difference(coarse, fine):
    """Subtract a doubled-resolution run after restricting it to the coarse grid."""
    if fine.x.size != 2 * coarse.x.size:
        raise ValueError("The fine grid must have twice as many points as the coarse grid.")
    fine_on_coarse_grid = fine.u[::2, ::2]
    if fine_on_coarse_grid.shape != coarse.u.shape:
        raise ValueError("The runs do not have matching time and space grids.")
    if not np.allclose(fine.x[::2], coarse.x) or not np.allclose(fine.t[::2], coarse.t):
        raise ValueError("The fine-grid points do not align with the coarse grid.")
    return coarse.u - fine_on_coarse_grid


def plot_error(error, run, title):
    """Plot a pointwise error over space and time."""
    plt.imshow(
        np.abs(error),
        origin="lower",
        aspect="auto",
        extent=(0.0, 1.0, run.t[0], run.t[-1]),
        interpolation="nearest",
    )
    plt.colorbar(label="absolute error")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title(title)
    plt.tight_layout()
    plt.show()
