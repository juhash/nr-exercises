"""
Selfconvergence in L2 norm 4 advection equation

du/dt + c du/dx = 0,  x [0,1) periodic

Q = u_h - u_{h/2} / u_{h/2} - u_{h/4}  ~  2^p
"low - medium / medium - high"
Expected:  Q = 4  ->  p = 2
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter



# Parameters
c = 1.0
T = 1.0
CFL = 0.5

resolucoes = [25, 50, 100, 200, 400]   # 5 lvls -> 4 diff


def f(x):
    return np.sin(2 * np.pi * x)


def u_exata(x, t):
    #(4 later) check error estimate
    return f((x - c * t) % 1.0)


# solver 
def rhs(u, dx):
    N = len(u)
    du_dx = np.zeros(N)
    for i in range(N):
        left = (i - 1) % N
        right = (i + 1) % N
        du_dx[i] = (u[right] - u[left]) / (2 * dx)
    return -c * du_dx


def rk4_step(u, dt, dx):
    k1 = rhs(u, dx)
    k2 = rhs(u + dt * k1 / 2, dx)
    k3 = rhs(u + dt * k2 / 2, dx)
    k4 = rhs(u + dt * k3, dx)
    return u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def resolver(N):
    dx = 1 / N
    dt = CFL * dx
    n_passos = round(T / dt)

    x = np.linspace(0, 1, N, endpoint=False)
    u = f(x)

    tempos = [0.0]
    historia = [u.copy()]
    for passo in range(n_passos):
        u = rk4_step(u, dt, dx)
        tempos.append((passo + 1) * dt)
        historia.append(u.copy())

    return x, np.array(tempos), np.array(historia)


# L2 norm 

def norma_L2(e, dx):
    soma = 0.0
    for i in range(len(e)):
        soma = soma + e[i] ** 2 * dx
    return np.sqrt(soma)


# run 4 5 resolutions and store 
sol = {}
for N in resolucoes:
    x, tempos, U = resolver(N)
    sol[N] = {"x": x, "t": tempos, "U": U}
    print(f"N = {N:4d} feito")


# Both solutions have to be expressed in the same points:
# Take the 2N (fine) grid to N (coarse) grid, through [::2, ::2]
# &calculate the norm with dx from the coarse grid

def diferenca(N):
    grossa = sol[N]["U"]
    fina_na_grossa = sol[2 * N]["U"][::2, ::2]
    D = grossa - fina_na_grossa
    dx = 1 / N
    normas = np.zeros(len(D))
    for n in range(len(D)):
        normas[n] = norma_L2(D[n], dx)
    return D, normas


dif = {}
for N in resolucoes[:-1]:          # 25, 50, 100, 200 
    D, normas = diferenca(N)
    dif[N] = {"D": D, "norma": normas, "t": sol[N]["t"]}


# Selfconvergence table t = T
print(f"\n{'par':>12} {'||u_h - u_h/2||':>16} {'Q':>7} {'p':>7}")
anterior = None
for N in resolucoes[:-1]:
    atual = dif[N]["norma"][-1]
    rotulo = f"{N}-{2 * N}"
    if anterior is None:
        print(f"{rotulo:>12} {atual:16.4e} {'-':>7} {'-':>7}")
    else:
        Q = anterior / atual
        print(f"{rotulo:>12} {atual:16.4e} {Q:7.3f} {np.log2(Q):7.3f}")
    anterior = atual


# The norms @the same times (N=50 grid)
# The norm from (N, 2N)lives in N's times. 
t_g = dif[50]["t"]
n50 = dif[50]["norma"]               # par 50-100
n100 = dif[100]["norma"][::2]        # par 100-200
n200 = dif[200]["norma"][::4]        # par 200-400

Q_t_1 = n50[1:] / n100[1:]           # em t = 0 as diferenças são zero
Q_t_2 = n100[1:] / n200[1:]


# (AI) Bonus norma do erro estimada sem a exata (Richardson)
# erro(u_100) ~ (u_50 - u_100) / (2^p - 1), ponto a ponto, logo também em norma.
p = 2
erro_estimado = n50 / (2**p - 1)

x100 = sol[100]["x"]
U100 = sol[100]["U"][::2]            # tempos de N=50
erro_verdadeiro = np.zeros(len(t_g))
for n in range(len(t_g)):
    e = U100[n] - u_exata(x100, t_g[n])
    erro_verdadeiro[n] = norma_L2(e, 1 / 100)

print(f"\n||erro|| de N=100 em t = T:")
print(f"  estimado (Richardson) : {erro_estimado[-1]:.4e}")
print(f"  verdadeiro            : {erro_verdadeiro[-1]:.4e}")



# Gráfico 1: normas das diferenças no tempo, rescaled
plt.figure(figsize=(8, 4.5))
plt.plot(t_g, n50, "-", lw=2, label="‖u50 − u100‖")
plt.plot(t_g, 4 * n100, "--", lw=2, label="4 × ‖u100 − u200‖")
plt.plot(t_g, 16 * n200, ":", lw=2, label="16 × ‖u200 − u400‖")
plt.xlabel("t")
plt.ylabel("norma L2 reescalada")
plt.title("Autoconvergência em norma: as curvas sobrepõem-se se p = 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv4_norma_no_tempo.png", dpi=130)


# Gráfico 2: ordem p(t)
plt.figure(figsize=(8, 4.5))
plt.plot(t_g[1:], np.log2(Q_t_1), "-", label="p de (50, 100, 200)")
plt.plot(t_g[1:], np.log2(Q_t_2), "--", label="p de (100, 200, 400)")
plt.axhline(2, color="k", lw=0.8)
plt.ylim(1, 3)
plt.xlabel("t")
plt.ylabel("ordem p")
plt.title("Ordem de autoconvergência em norma, ao longo do tempo")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv4_ordem_no_tempo.png", dpi=130)


# Gráfico 3: log-log de ||u_h - u_{h/2}|| vs h
hs = np.array([1 / N for N in resolucoes[:-1]])
ns = np.array([dif[N]["norma"][-1] for N in resolucoes[:-1]])

plt.figure(figsize=(7, 5))
plt.loglog(hs, ns, "o-", label="‖u_h − u_{h/2}‖ em t = T")
plt.loglog(hs, ns[0] * (hs / hs[0])**2, "k:", label="declive 2")
plt.xlabel("h = dx (da grelha grossa do par)")
plt.ylabel("norma da diferença")
plt.title("Autoconvergência em norma: o declive é a ordem")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.tight_layout()
plt.savefig("conv4_loglog.png", dpi=130)


# Gráfico 4: norma do erro estimada contra a verdadeira
plt.figure(figsize=(8, 4.5))
plt.plot(t_g, erro_verdadeiro, "k-", lw=2, label="‖erro‖ verdadeiro de N=100")
plt.plot(t_g[::4], erro_estimado[::4], "o", ms=4, label="‖u50 − u100‖ / 3")
plt.xlabel("t")
plt.ylabel("norma L2 do erro")
plt.title("Barra de erro sem solução exata")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv4_estimativa_erro.png", dpi=130)


# Movie time! : diferenças em x (esq.) e as suas normas a crescer (dir.)
x50 = sol[50]["x"]
D50 = dif[50]["D"]                       # já na grelha de 50
D100_em_50 = dif[100]["D"][::2, ::2]     # tempos e pontos de 50
D200_em_50 = dif[200]["D"][::4, ::4]

fig, (ax_d, ax_n) = plt.subplots(1, 2, figsize=(11, 4.5))

l_d1, = ax_d.plot([], [], "o-", ms=3, label="u50 − u100")
l_d2, = ax_d.plot([], [], "s--", ms=3, label="4 × (u100 − u200)")
l_d3, = ax_d.plot([], [], "^:", ms=3, label="16 × (u200 − u400)")
lim = 1.1 * np.max(np.abs(D50))
ax_d.set_xlim(0, 1)
ax_d.set_ylim(-lim, lim)
ax_d.set_xlabel("x")
ax_d.set_ylabel("diferença reescalada")
ax_d.legend(loc="upper right", fontsize=8)
ax_d.grid(True)

l_n1, = ax_n.plot([], [], "-", lw=2, label="‖u50 − u100‖")
l_n2, = ax_n.plot([], [], "--", lw=2, label="4 × ‖u100 − u200‖")
l_n3, = ax_n.plot([], [], ":", lw=2, label="16 × ‖u200 − u400‖")
ax_n.set_xlim(0, T)
ax_n.set_ylim(0, 1.1 * n50.max())
ax_n.set_xlabel("t")
ax_n.set_ylabel("norma reescalada")
ax_n.legend(loc="upper left", fontsize=8)
ax_n.grid(True)
titulo = fig.suptitle("")


def desenhar(n):
    l_d1.set_data(x50, D50[n])
    l_d2.set_data(x50, 4 * D100_em_50[n])
    l_d3.set_data(x50, 16 * D200_em_50[n])
    l_n1.set_data(t_g[:n + 1], n50[:n + 1])
    l_n2.set_data(t_g[:n + 1], 4 * n100[:n + 1])
    l_n3.set_data(t_g[:n + 1], 16 * n200[:n + 1])
    titulo.set_text(f"t = {t_g[n]:.2f}")
    return l_d1, l_d2, l_d3, l_n1, l_n2, l_n3, titulo


filme = FuncAnimation(fig, desenhar, frames=len(t_g), interval=50)
filme.save("conv4_filme.gif", writer=PillowWriter(fps=20))

plt.show()