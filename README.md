# Numerical relativity exercises

Exercises in Python on finite-difference methods for wave-like equations, which I am working through as a first step towards numerical relativity. Work in progress.

## Contents

### 1. Linear advection equation (`advection/`)

Solves `du/dt + c du/dx = 0` on a periodic domain, with second-order central differences in space and fourth-order Runge–Kutta (RK4) in time.

| File | What it does |
| --- | --- |
| `advection.py`, `advection.ipynb` | Basic solver. The notebook also compares the result with the exact solution. |
| `advection_wdissipation.ipynb` | Adds Kreiss–Oliger dissipation and compares several strengths, on a smooth and on a high-frequency profile. |
| `advectionconvergence/` | Convergence studies, listed below. |

The convergence studies compare runs at several resolutions:

| Script | Compared with | Measured |
| --- | --- | --- |
| `exact_pointconvergence.py` | Exact solution | At each grid point |
| `exact_norm.py` | Exact solution | In the L2 and maximum norms |
| `self_pointconvergence.py` | The solver at other resolutions | At each grid point |
| `self_norm.py` | The solver at other resolutions | In the L2 norm |

All four give the expected second order. L2 error against the exact solution after one full period (`exact_norm.py`):

| Grid points | L2 error | Observed order |
| --- | --- | --- |
| 25 | 4.663e-02 | |
| 50 | 1.168e-02 | 1.997 |
| 100 | 2.923e-03 | 1.999 |
| 200 | 7.308e-04 | 2.000 |
| 400 | 1.827e-04 | 2.000 |

`self_pointconvergence.py` also shows a limit of self-convergence: a code with the wrong wave speed still converges at second order, but to the wrong solution. Only the comparison with the exact solution reveals the mistake.

### 2. Wave equation in spherical symmetry (`spherwaves/`)

`spherical1.py` solves `d²phi/dt² = d²phi/dr² + (2/r) dphi/dr` as a first-order system for `phi`, `Phi = dphi/dr` and `Pi = dphi/dt`:

- a staggered grid, so that no point falls on `r = 0`
- the Evans method for the divergence term near the origin
- ghost points filled by parity at the origin and by an outgoing-wave condition at the outer edge
- RK4 in time
- optional Kreiss–Oliger dissipation, switched off by default

The script evolves a Gaussian shell that starts at rest, and compares it with the exact solution.

**Still to do:** convergence tests and noise diagnostics.

## Running the code

Requires Python 3 with NumPy and Matplotlib, and Jupyter for the notebooks.

```bash
pip install numpy matplotlib notebook
python spherwaves/spherical1.py
cd advection/advectionconvergence
python exact_norm.py
```

The convergence scripts save their figures and animations in the current folder.

## Use of AI tools

The code was written with the help of AI tools. The two reports in `spherwaves/` (`sphericalwavequation.pdf`, on the theory, and `design_sphericalwave.pdf`, on the design of the solver) were written with Claude, from Anthropic. I use them as study notes. The design report was prepared before `spherical1.py`, which is why it says that the solver is not yet written.
