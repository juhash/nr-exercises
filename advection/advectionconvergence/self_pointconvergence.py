"""
Point selfconvergence

du/dt + c du/dx = 0,  x em [0,1) periódico

    Q(x,t) = (u_h - u_{h/2}) / (u_{h/2} - u_{h/4})  ~  2^p
Expected:  Q = 4  ->  p = 2
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# Parâmetros físicos e numéricos

c = 1.0
T = 1.0
CFL = 0.5

resolucoes = [50, 100, 200, 400]   # quatro níveis -> dois valores de p


def f(x):
    return np.sin(2 * np.pi * x)


def u_exata(x, t):
    """Só a usamos no fim, para verificar a estimativa de erro."""
    return f((x - c * t) % 1.0)



# O solver

def rhs(u, dx, c_num):
    N = len(u)
    du_dx = np.zeros(N)
    for i in range(N):
        left = (i - 1) % N
        right = (i + 1) % N
        du_dx[i] = (u[right] - u[left]) / (2 * dx)
    return -c_num * du_dx


def rk4_step(u, dt, dx, c_num):
    k1 = rhs(u, dx, c_num)
    k2 = rhs(u + dt * k1 / 2, dx, c_num)
    k3 = rhs(u + dt * k2 / 2, dx, c_num)
    k4 = rhs(u + dt * k3, dx, c_num)
    return u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def resolver(N, c_num=c):
    """c_num é a velocidade que o código usa. Normalmente c_num = c."""
    dx = 1 / N
    dt = CFL * dx
    n_passos = round(T / dt)

    x = np.linspace(0, 1, N, endpoint=False)
    u = f(x)

    tempos = [0.0]
    historia = [u.copy()]
    for passo in range(n_passos):
        u = rk4_step(u, dt, dx, c_num)
        tempos.append((passo + 1) * dt)
        historia.append(u.copy())

    return x, np.array(tempos), np.array(historia)


# Correr as quatro resoluções

sol = {}
for N in resolucoes:
    x, tempos, U = resolver(N)
    sol[N] = {"x": x, "t": tempos, "U": U}
    print(f"N = {N:4d} feito")


# Pôr as 4 soluções nos pontos da coarse grid

# As in the 1st convergence study: x_i (N=50) = x_2i (N=100) = x_4i (N=200) = x_8i (N=400),
# e o mesmo nos tempos.
x_g = sol[50]["x"]
t_g = sol[50]["t"]
u_50 = sol[50]["U"]
u_100 = sol[100]["U"][::2, ::2]
u_200 = sol[200]["U"][::4, ::4]
u_400 = sol[400]["U"][::8, ::8]



# As diferenças entre resoluções consecutivas

# Se u_h = u + C h^p, então
#   u_h     - u_{h/2} = C h^p     (1 - 2^-p)
#   u_{h/2} - u_{h/4} = C (h/2)^p (1 - 2^-p)
# e a razão é 2^p. A solução exata u cancelou.
D1 = u_50 - u_100      # "grosso - médio"
D2 = u_100 - u_200     # "médio - fino"
D3 = u_200 - u_400     # "fino - muito fino"



# Fator Q e ordem p num ponto escolhido

i_ponto = 5    # x* = 0.1
n_final = -1   # t* = T

Q1 = D1[n_final, i_ponto] / D2[n_final, i_ponto]
Q2 = D2[n_final, i_ponto] / D3[n_final, i_ponto]
print(f"\nNo ponto x* = {x_g[i_ponto]:.2f}, t* = {t_g[n_final]:.2f}:")
print(f"  u50 - u100   = {D1[n_final, i_ponto]: .4e}")
print(f"  u100 - u200  = {D2[n_final, i_ponto]: .4e}")
print(f"  u200 - u400  = {D3[n_final, i_ponto]: .4e}")
print(f"  Q (50,100,200)  = {Q1:.3f}   ->  p = {np.log2(Q1):.3f}")
print(f"  Q (100,200,400) = {Q2:.3f}   ->  p = {np.log2(Q2):.3f}")



# Bónus: estimar o erro SEM a solução exata (Richardson)

# De u_h - u_{h/2} = C h^p (1 - 2^-p) tira-se o erro da resolução fine:
#   erro(u_{h/2}) = C (h/2)^p  ~  (u_h - u_{h/2}) / (2^p - 1)
p = 2
erro_estimado_100 = D1 / (2**p - 1)
erro_verdadeiro_100 = u_100 - u_exata(x_g[None, :], t_g[:, None])

print(f"\nErro de N=100 em x* = {x_g[i_ponto]:.2f}, t = T:")
print(f"  estimado (Richardson) : {erro_estimado_100[n_final, i_ponto]: .4e}")
print(f"  verdadeiro            : {erro_verdadeiro_100[n_final, i_ponto]: .4e}")



# Gráfico 1: diferenças reescaladas em t = T

# Se p = 2: D1 = 4 D2 = 16 D3. As três curvas sobrepõem-se.
plt.figure(figsize=(8, 4.5))
plt.plot(x_g, D1[-1], "o-", label="u50 − u100")
plt.plot(x_g, 4 * D2[-1], "s--", label="4 × (u100 − u200)")
plt.plot(x_g, 16 * D3[-1], "^:", label="16 × (u200 − u400)")
plt.xlabel("x")
plt.ylabel("diferença em t = T")
plt.title("Autoconvergência pontual: as curvas sobrepõem-se se p = 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv3_diferencas_reescaladas.png", dpi=130)



# Gráfico 2: ordem p(x) em t = T

p_x_1 = np.log2(np.abs(D1[-1] / D2[-1]))
p_x_2 = np.log2(np.abs(D2[-1] / D3[-1]))

plt.figure(figsize=(8, 4.5))
plt.plot(x_g, p_x_1, "o-", label="p de (50, 100, 200)")
plt.plot(x_g, p_x_2, "s--", label="p de (100, 200, 400)")
plt.axhline(2, color="k", lw=0.8)
plt.ylim(1, 3)
plt.xlabel("x")
plt.ylabel("ordem p")
plt.title("Ordem de autoconvergência ponto a ponto, t = T")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv3_ordem_pontual.png", dpi=130)



# Gráfico 3: erro estimado contra erro verdadeiro

plt.figure(figsize=(8, 4.5))
plt.plot(x_g, erro_verdadeiro_100[-1], "k-", lw=2, label="erro verdadeiro de N=100")
plt.plot(x_g, erro_estimado_100[-1], "o", ms=4, label="(u50 − u100) / 3")
plt.xlabel("x")
plt.ylabel("erro em t = T")
plt.title("Estimar o erro sem conhecer a solução exata")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("conv3_estimativa_erro.png", dpi=130)


# Trap!: um código errado que autoconverge

# O código usa c = 1.05 em vez de 1. Converge, mas para a solução de outra equação. O teste de autoconvergência não vê isto.
c_errado = 1.05
bug = {}
for N in [50, 100, 200]:
    x, tempos, U = resolver(N, c_num=c_errado)
    bug[N] = U

b_50 = bug[50]
b_100 = bug[100][::2, ::2]
b_200 = bug[200][::4, ::4]

Q_bug = (b_50[-1, i_ponto] - b_100[-1, i_ponto]) / (b_100[-1, i_ponto] - b_200[-1, i_ponto])
e_bug_100 = b_100[-1] - u_exata(x_g, T)
e_bug_200 = b_200[-1] - u_exata(x_g, T)

print(f"\nCódigo com c = {c_errado} (errado):")
print(f"  autoconvergência: Q = {Q_bug:.3f}  ->  p = {np.log2(Q_bug):.3f}   (passa)")
print(f"  max|erro| contra a exata, N=100: {np.max(np.abs(e_bug_100)):.3e}")
print(f"  max|erro| contra a exata, N=200: {np.max(np.abs(e_bug_200)):.3e}   (não desce: chumba)")

fig_b, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.5))

ax_a.plot(x_g, b_50[-1] - b_100[-1], "o-", label="u50 − u100")
ax_a.plot(x_g, 4 * (b_100[-1] - b_200[-1]), "s--", label="4 × (u100 − u200)")
ax_a.set_title("Autoconvergência: passa (p = 2)")
ax_a.set_xlabel("x")
ax_a.legend(fontsize=9)
ax_a.grid(True)

ax_b.plot(x_g, e_bug_100, "o-", label="erro contra a exata, N=100")
ax_b.plot(x_g, e_bug_200, "s--", label="erro contra a exata, N=200")
ax_b.set_title("Contra a exata: o erro não desce")
ax_b.set_xlabel("x")
ax_b.legend(fontsize=9)
ax_b.grid(True)

fig_b.suptitle(f"Código com c = {c_errado}: converge, mas para a equação errada")
fig_b.tight_layout()
fig_b.savefig("conv3_armadilha.png", dpi=130)



# Movie time! : diferenças rescaled ao longo do tempo

fig, ax = plt.subplots(figsize=(8, 4.5))
linha_1, = ax.plot([], [], "o-", label="u50 − u100")
linha_2, = ax.plot([], [], "s--", label="4 × (u100 − u200)")
linha_3, = ax.plot([], [], "^:", label="16 × (u200 − u400)")
lim = 1.1 * np.max(np.abs(D1))
ax.set_xlim(0, 1)
ax.set_ylim(-lim, lim)
ax.set_xlabel("x")
ax.set_ylabel("diferença reescalada")
ax.legend(loc="upper right")
ax.grid(True)
titulo = ax.set_title("")


def desenhar(n):
    linha_1.set_data(x_g, D1[n])
    linha_2.set_data(x_g, 4 * D2[n])
    linha_3.set_data(x_g, 16 * D3[n])
    titulo.set_text(f"t = {t_g[n]:.2f}")
    return linha_1, linha_2, linha_3, titulo


filme = FuncAnimation(fig, desenhar, frames=len(t_g), interval=50)
filme.save("conv3_filme.gif", writer=PillowWriter(fps=20))

plt.show()