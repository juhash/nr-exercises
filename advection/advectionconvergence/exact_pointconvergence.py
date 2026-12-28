"""
Estudo de convergência 1: solução exata, convergência PONTUAL.

Equação:   du/dt + c du/dx = 0,  x em [0,1) periódico
Exata:     u(x,t) = f(x - c t)
Esquema:   diferenças centradas em x (ordem 2) + RK4 em t (ordem 4)
Esperado:  erro(x*, t*) ~ C(x*, t*) * dx^2   ->   p = 2
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

c = 1.0       # velocidade de advecção
T = 1.0       # tempo final (uma volta completa ao domínio)
CFL = 0.5     # dt = CFL * dx  -> dt diminui quando dx diminui

resolucoes = [50, 100, 200]   # cada uma é o dobro da anterior

def f(x):
    """Dado inicial."""
    return np.sin(2 * np.pi * x)


def u_exata(x, t):
    """Solução exata: o perfil inicial deslocado de c*t.
    O '% 1.0' implementa a periodicidade."""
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
    """Corre a simulação com N pontos. Devolve x, os tempos e u em cada tempo."""
    dx = 1 / N
    dt = CFL * dx
    n_passos = round(T / dt)          # número inteiro de passos: chegamos a T exato

    x = np.linspace(0, 1, N, endpoint=False)
    u = f(x)

    tempos = [0.0]
    historia = [u.copy()]
    for passo in range(n_passos):
        u = rk4_step(u, dt, dx)
        tempos.append((passo + 1) * dt)
        historia.append(u.copy())

    return x, np.array(tempos), np.array(historia)


# 3. Correr as três resoluções e calcular o erro em cada ponto

resultados = {}
for N in resolucoes:
    x, tempos, U = resolver(N)

    erro = np.zeros_like(U)
    for n in range(len(tempos)):
        erro[n] = U[n] - u_exata(x, tempos[n])

    resultados[N] = {"x": x, "t": tempos, "erro": erro}
    print(f"N = {N:4d}:  max|erro| em t = T  ->  {np.max(np.abs(erro[-1])):.3e}")

# 4. Pôr as três resoluções nos MESMOS pontos (x, t)

# A coarse grid é um subconjunto das finas:
# x_i (N=50) = x_2i (N=100) = x_4i (N=200)
# o mesmo para t, porque dt também se divide por 2.
# Por isso basta saltar de 2 em 2 e de 4 em 4.
x_g = resultados[50]["x"]
t_g = resultados[50]["t"]
e_50 = resultados[50]["erro"]
e_100 = resultados[100]["erro"][::2, ::2]
e_200 = resultados[200]["erro"][::4, ::4]


# Ordem de convergência num ponto escolhido

i_ponto = 5      # x* = 0.1
print(f"\nNo ponto x* = {x_g[i_ponto]:.2f}, t* = {t_g[-1]:.2f}:")
print(f"  erro N=50  : {e_50[-1, i_ponto]: .4e}")
print(f"  erro N=100 : {e_100[-1, i_ponto]: .4e}")
print(f"  erro N=200 : {e_200[-1, i_ponto]: .4e}")
p1 = np.log2(e_50[-1, i_ponto] / e_100[-1, i_ponto])
p2 = np.log2(e_100[-1, i_ponto] / e_200[-1, i_ponto])
print(f"  p (50->100)  = {p1:.3f}")
print(f"  p (100->200) = {p2:.3f}")

# Previsão analítica do erro (ver explicação): A = c k^3 dx^2 T / 6
k = 2 * np.pi
A = c * k**3 * (1 / 50)**2 * T / 6
print(f"  previsão analítica para N=50: {A * np.cos(k * (x_g[i_ponto] - c*T)): .4e}")



# Gráfico 1: erros reescalados em t = T

# Se p = 2, então  e_50 = 4 * e_100 = 16 * e_200.
# As três curvas têm de cair umas em cima das outras.
plt.figure(figsize=(8, 4.5))
plt.plot(x_g, e_50[-1], "o-", label="N=50")
plt.plot(x_g, 4 * e_100[-1], "s--", label="4 × (N=100)")
plt.plot(x_g, 16 * e_200[-1], "^:", label="16 × (N=200)")
plt.xlabel("x")
plt.ylabel("erro em t = T")
plt.title("Convergência pontual: as curvas sobrepõem-se se p = 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv1_erros_reescalados.png", dpi=130)



# Gráfico 2: ordem p(x) em cada ponto, em t = T

p_50_100 = np.log2(np.abs(e_50[-1] / e_100[-1]))
p_100_200 = np.log2(np.abs(e_100[-1] / e_200[-1]))

plt.figure(figsize=(8, 4.5))
plt.plot(x_g, p_50_100, "o-", label="p (50→100)")
plt.plot(x_g, p_100_200, "s--", label="p (100→200)")
plt.axhline(2, color="k", lw=0.8)
plt.ylim(1, 3)
plt.xlabel("x")
plt.ylabel("ordem p")
plt.title("Ordem de convergência ponto a ponto, t = T")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv1_ordem_pontual.png", dpi=130)


# Filme!!!: erros reescalados ao longo do tempo

fig, ax = plt.subplots(figsize=(8, 4.5))
linha_50, = ax.plot([], [], "o-", label="N=50")
linha_100, = ax.plot([], [], "s--", label="4 × (N=100)")
linha_200, = ax.plot([], [], "^:", label="16 × (N=200)")
lim = 1.1 * np.max(np.abs(e_50))
ax.set_xlim(0, 1)
ax.set_ylim(-lim, lim)
ax.set_xlabel("x")
ax.set_ylabel("erro reescalado")
ax.legend(loc="upper right")
ax.grid(True)
titulo = ax.set_title("")


def desenhar(n):
    linha_50.set_data(x_g, e_50[n])
    linha_100.set_data(x_g, 4 * e_100[n])
    linha_200.set_data(x_g, 16 * e_200[n])
    titulo.set_text(f"t = {t_g[n]:.2f}")
    return linha_50, linha_100, linha_200, titulo


filme = FuncAnimation(fig, desenhar, frames=len(t_g), interval=50)
filme.save("conv1_filme.gif", writer=PillowWriter(fps=20))

plt.show()