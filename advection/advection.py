import numpy as np
import matplotlib.pyplot as plt

"""
sqrt(int(f(x)^2 dx)) = norm(error) 

f(x) = low - medium / medium - high

norm(low)/norm(high) = ratio of error norms
log_2(norm(low)/norm(high)) / log_2(h_low/h_high) = order of convergence

"""


"""
We're computing first the right-hand side of the advection equation:
    du/dt + c * du/dx = 0
    du/dt = -c * du/dx

To compute the spatial derivative,we "discretize" our function into a 
spatial grid with N points of x.

We fix t, so u can be treated as u(x).
"""

N = 100

x = np.linspace(0, 1, N, endpoint=False)

dx = 1/N
c = 1  # advection speed

"""
def f(x):
    # to be defined with any function!
    pass
"""

def f(x):
    return np.sin(2 * np.pi * x)

# initial condition: u(x,0) = f(x)
u = np.array([f(xi) for xi in x])

def rhs(u):

    # Initialize du/dx
    du_dx = np.zeros(N)

    # Central difference

    for i in range(N):

        left = (i - 1) % N
        right = (i + 1) % N

        du_dx[i] = (u[right] - u[left]) / (2 * dx)

    # PDE:
    # du/dt = -c * du/dx

    du_dt = -c * du_dx

    return du_dt

""" NOTE: The periodic condition is included by using the %N operator,
after having excluded x=1 from the grid.
Had we included x=1, the implemetation would be the following:

du_dx = np.zeros(N)

# x = 0
du_dx[0] = (u[1] - u[N - 2]) / (2 * dx)

# Interior points
for i in range(1, N - 1):
    du_dx[i] = (u[i + 1] - u[i - 1]) / (2 * dx)

# x = 1
du_dx[N - 1] = du_dx[0]

"""

"""
Having defined the spatial derivative,
we can now compute the right-hand side of the advection equation,
having now N ODEs to solve (1 for each point in the x grid)
which we will do with the RK4 method.
"""

def rk4_step(u):

    k1 = rhs(u)

    k2 = rhs(u + dt * k1 / 2)

    k3 = rhs(u + dt * k2 / 2)

    k4 = rhs(u + dt * k3)

    u_new = u + dt * (k1 + 2*k2 + 2*k3 + k4) / 6

    return u_new


# 5. Time integration

T = 1.0 #max
dt = 0.01 #step

t = 0.0 #start

times = [t]
u_history = [u.copy()] #what the solution looks like @ each time


while t < T:

    u = rk4_step(
        u
    )

    t += dt

    times.append(t)
    u_history.append(u.copy())


# 6. Convert history to array

U = np.asarray(u_history)

# 7. Plot

X, Time = np.meshgrid(x, times)

fig = plt.figure()

ax = fig.add_subplot(
    111,
    projection="3d"
)

ax.plot_surface(
    X,
    Time,
    U,
    cmap="viridis"
)

ax.set_xlabel("x")
ax.set_ylabel("t")
ax.set_zlabel("u(x,t)")

plt.show()

"""
Convergence studies:
1. Exact solution, pointwise convergence
2. Exact solution, Norm convergence
3. Self-convergence, pointwise
4. Self-convergence, norm

1. Exact solution, pointwise convergence
@ each time t and point in the grid, compute the error between the numerical solution and the exact solution.

2. Exact solution, Norm convergence
L2 norm of the error between the numerical solution and the exact solution:
sqrt(int(f(x)^2 dx)) = norm(error)                           <- watch out for the integral, as insofar f(x) is defined on a discrete grid

(we will have to approximate the integral with a sum over the grid points, multiplied by dx)

Then compute:
norm(low)/norm(high) = ratio of error norms
And finally:
log_2(norm(low)/norm(high)) / log_2(h_low/h_high) = order of convergence

3. Self-convergence, pointwise
@ each time t and point in the grid, compute the error between 
the numerical solution at low resolution and the numerical solution at high resolution

4. Self-convergence, norm
L2 norm of the error between the numerical solution 
@ low resolution and the numerical solution @ high resolution
Eg:
f(x) = low - medium / medium - high

norm(low)/norm(high) = ratio of error norms
log_2(norm(low)/norm(high)) / log_2(h_low/h_high) = order of convergence

PLot:
Animation of the solution @ different resolutions,
and the error between them, @ each time t and point in the grid.
+ some more (idk honestly)

"""