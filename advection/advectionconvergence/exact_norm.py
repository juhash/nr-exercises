"""
Exact solution, norm convergence

du/dt + c du/dx = 0,  x em [0,1) periódico
Exata:     u(x,t) = f(x - c t)

e_2 = sqrt( soma_i  e_i^2 * dx )      ~ integral of e(x)^2 dx
Expected:  e_h ~ K * h^2   ->   p = log2( e_h / e_{h/2} ) = 2
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# Parâmetros físicos e numéricos 

c = 1.0
T = 1.0
CFL = 0.5

resolucoes = [50, 100, 200]               # para as curvas no tempo e o filme
resolucoes_loglog = [25, 50, 100, 200, 400]  # para o gráfico log-log


def f(x):
    return np.sin(2 * np.pi * x)


def u_exata(x, t):
    return f((x - c * t) % 1.0)


# O solver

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


# As normas

def norma_L2(e, dx):
    """Aproximação discreta de sqrt( integral e(x)^2 dx ).
    O integral vira uma soma de retângulos de largura dx."""
    soma = 0.0
    for i in range(len(e)):
        soma = soma + e[i] ** 2 * dx
    return np.sqrt(soma)


def norma_Linf(e):
    """O pior ponto da grelha."""
    return np.max(np.abs(e))


def norma_sem_dx(e):
    """ERRADA de propósito: sem o dx, a soma cresce com o número de pontos."""
    soma = 0.0
    for i in range(len(e)):
        soma = soma + e[i] ** 2
    return np.sqrt(soma)


# Correr e guardar a norma do erro em cada tempo

resultados = {}
for N in resolucoes_loglog:
    x, tempos, U = resolver(N)
    dx = 1 / N

    L2 = np.zeros(len(tempos))
    for n in range(len(tempos)):
        erro = U[n] - u_exata(x, tempos[n])
        L2[n] = norma_L2(erro, dx)

    erro_final = U[-1] - u_exata(x, tempos[-1])
    resultados[N] = {
        "x": x, "t": tempos, "U": U, "L2": L2,
        "L2_final": L2[-1],
        "Linf_final": norma_Linf(erro_final),
        "semdx_final": norma_sem_dx(erro_final),
    }


# Tabela de convergência em t = T

k = 2 * np.pi
print(f"{'N':>5} {'e_2':>11} {'p_L2':>6} {'e_inf':>11} {'p_inf':>6}"
      f" {'sem dx':>11} {'p_semdx':>8} {'previsto L2':>12}")
anterior = None
for N in resolucoes_loglog:
    r = resultados[N]
    previsto = c * k**3 * (1 / N)**2 * T / (6 * np.sqrt(2))
    if anterior is None:
        print(f"{N:5d} {r['L2_final']:11.3e} {'-':>6} {r['Linf_final']:11.3e} {'-':>6}"
              f" {r['semdx_final']:11.3e} {'-':>8} {previsto:12.3e}")
    else:
        p2 = np.log2(anterior["L2_final"] / r["L2_final"])
        pinf = np.log2(anterior["Linf_final"] / r["Linf_final"])
        psd = np.log2(anterior["semdx_final"] / r["semdx_final"])
        print(f"{N:5d} {r['L2_final']:11.3e} {p2:6.3f} {r['Linf_final']:11.3e} {pinf:6.3f}"
              f" {r['semdx_final']:11.3e} {psd:8.3f} {previsto:12.3e}")
    anterior = r


# Pôr as normas nos MESMOS tempos para calcular p(t)

# A norma já resume o espaço, por isso só é preciso alinhar o tempo:
# t_n (N=50) = t_2n (N=100) = t_4n (N=200).
t_g = resultados[50]["t"]
L2_50 = resultados[50]["L2"]
L2_100 = resultados[100]["L2"][::2]
L2_200 = resultados[200]["L2"][::4]

# Em t = 0 o erro é zero (dado inicial exato): começamos em n = 1.
p_t_1 = np.log2(L2_50[1:] / L2_100[1:])
p_t_2 = np.log2(L2_100[1:] / L2_200[1:])


# Gráfico 1: e_2 ao longo do tempo, reescalado

plt.figure(figsize=(8, 4.5))
plt.plot(t_g, L2_50, "-", lw=2, label="N=50")
plt.plot(t_g, 4 * L2_100, "--", lw=2, label="4 × (N=100)")
plt.plot(t_g, 16 * L2_200, ":", lw=2, label="16 × (N=200)")
A50 = c * k**3 * (1 / 50)**2 / (6 * np.sqrt(2))
plt.plot(t_g, A50 * t_g, "k-", lw=0.8, label="previsão: c k³ h² t / (6√2)")
plt.xlabel("t")
plt.ylabel("e_2 reescalada")
plt.title("Norma L2 do erro: cresce linearmente e as curvas sobrepõem-se se p = 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv2_norma_no_tempo.png", dpi=130)


# Gráfico 2: ordem p(t)

plt.figure(figsize=(8, 4.5))
plt.plot(t_g[1:], p_t_1, "-", label="p (50→100)")
plt.plot(t_g[1:], p_t_2, "--", label="p (100→200)")
plt.axhline(2, color="k", lw=0.8)
plt.ylim(1, 3)
plt.xlabel("t")
plt.ylabel("ordem p")
plt.title("Ordem de convergência em norma L2, ao longo do tempo")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv2_ordem_no_tempo.png", dpi=130)


# Gráfico 3: log-log de e contra h, em t = T

hs = np.array([1 / N for N in resolucoes_loglog])
L2s = np.array([resultados[N]["L2_final"] for N in resolucoes_loglog])
Linfs = np.array([resultados[N]["Linf_final"] for N in resolucoes_loglog])
semdx = np.array([resultados[N]["semdx_final"] for N in resolucoes_loglog])

plt.figure(figsize=(7, 5))
plt.loglog(hs, L2s, "o-", label="e_2 (com dx)")
plt.loglog(hs, Linfs, "s-", label="e_inf")
plt.loglog(hs, semdx, "^--", label="sem dx (errada)")
plt.loglog(hs, L2s[0] * (hs / hs[0])**2, "k:", label="declive 2")
plt.loglog(hs, semdx[0] * (hs / hs[0])**1.5, "k-.", lw=0.8, label="declive 1.5")
plt.xlabel("h = dx")
plt.ylabel("norma do erro em t = T")
plt.title("Convergência em norma: o declive é a ordem")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.tight_layout()
plt.savefig("conv2_loglog.png", dpi=130)


# Filme :D: solução (esq.) e norma do erro a crescer (dir.)

fig, (ax_u, ax_e) = plt.subplots(1, 2, figsize=(11, 4.5))

x_fino = np.linspace(0, 1, 400)
linha_ex, = ax_u.plot([], [], "k-", lw=1, label="exata")
linhas_u = {}
for N, estilo in zip(resolucoes, ["o", "s", "^"]):
    linhas_u[N], = ax_u.plot([], [], estilo, ms=3, label=f"N={N}")
ax_u.set_xlim(0, 1)
ax_u.set_ylim(-1.2, 1.2)
ax_u.set_xlabel("x")
ax_u.set_ylabel("u")
ax_u.legend(loc="upper right", fontsize=8)
ax_u.grid(True)

linhas_e = {}
for N, fator, estilo in zip(resolucoes, [1, 4, 16], ["-", "--", ":"]):
    rotulo = f"N={N}" if fator == 1 else f"{fator} × (N={N})"
    linhas_e[N], = ax_e.plot([], [], estilo, lw=2, label=rotulo)
ax_e.set_xlim(0, T)
ax_e.set_ylim(0, 1.1 * L2_50.max())
ax_e.set_xlabel("t")
ax_e.set_ylabel("e_2 reescalada")
ax_e.legend(loc="upper left", fontsize=8)
ax_e.grid(True)
titulo = fig.suptitle("")


def desenhar(n):
    t = t_g[n]
    linha_ex.set_data(x_fino, u_exata(x_fino, t))
    for N, passo in zip(resolucoes, [1, 2, 4]):
        r = resultados[N]
        linhas_u[N].set_data(r["x"], r["U"][passo * n])
    linhas_e[50].set_data(t_g[:n + 1], L2_50[:n + 1])
    linhas_e[100].set_data(t_g[:n + 1], 4 * L2_100[:n + 1])
    linhas_e[200].set_data(t_g[:n + 1], 16 * L2_200[:n + 1])
    titulo.set_text(f"t = {t:.2f}")
    return list(linhas_u.values()) + list(linhas_e.values()) + [linha_ex, titulo]


filme = FuncAnimation(fig, desenhar, frames=len(t_g), interval=50)
filme.save("conv2_filme.gif", writer=PillowWriter(fps=20))

plt.show()