import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Parameters
m = 37.0
I_body = 0.98
V_disp = 0.0361
KG = 0.08
GM_L = 0.21
I_L = 0.0209
A_wp = 0.02835
a = 0.80
b = 0.095
gamma = 0.1187 # Geometric factor
rho = 1025
g = 9.81
S_foil = 0.020
AR = 2.0
e = 0.90
C_D0 = 0.20
c_h = 90.0
C_p = 1.5
l_foil = 0.75
u_star = 1.5 # Equilibrium speed

# Derived Parameters
m_aw = rho * (4/3) * np.pi * a * b**2
m_au = gamma * rho * (4/3) * np.pi * a * b**2
I_a = rho * (4/15) * np.pi * a**3 * b**2

M_u = m + m_au
M_w = m + m_aw
J_y = I_body + I_a

K_h = rho * g * A_wp
K_p = rho * g * V_disp * GM_L

a_L = (2 * np.pi * AR) / (2 + AR * e)
Lambda = 0.5 * rho * S_foil * a_L

# Matrix A
A = np.zeros((5, 5))
# u_dot
A[0, 0] = -(rho * S_foil * C_D0 * u_star) / M_u
# w_dot
A[1, 1] = (-c_h - Lambda * u_star) / M_w
A[1, 2] = -K_h / M_w
A[1, 3] = (Lambda * u_star**2) / M_w
# z_dot
A[2, 1] = 1.0
# theta_dot
A[3, 4] = 1.0
# q_dot
A[4, 1] = (l_foil * Lambda * u_star) / J_y
A[4, 3] = (-K_p - l_foil * Lambda * u_star**2) / J_y
A[4, 4] = -C_p / J_y

# Matrix B (Propulsion)
B = np.zeros((5, 1))
B[0, 0] = 1.0 / M_u

# Matrix B_dist (Pitch Moment Disturbance)
B_dist = np.zeros((5, 1))
B_dist[4, 0] = 1.0 / J_y

# Bode Computation
w_freq = np.logspace(-2, 2, 1000)

sys_surge = signal.StateSpace(A, B, np.eye(5), np.zeros((5, 1)))
sys_pitch = signal.StateSpace(A, B_dist, np.eye(5), np.zeros((5, 1)))

w1, H1 = signal.freqresp(sys_surge, w=w_freq)
mag1 = 20 * np.log10(np.abs(H1[0, 0, :]))
phase1 = np.angle(H1[0, 0, :], deg=True)

w2, H2 = signal.freqresp(sys_pitch, w=w_freq)
mag2 = 20 * np.log10(np.abs(H2[3, 0, :])) # theta
phase2 = np.angle(H2[3, 0, :], deg=True)

# Plot Surge
plt.figure(figsize=(8, 6))
plt.subplot(2, 1, 1)
plt.semilogx(w1, mag1)
plt.title('Diagrama de Bode: Dinâmica Longitudinal (Surge)')
plt.ylabel('Magnitude [dB]')
plt.grid(True, which="both", ls="-")
plt.subplot(2, 1, 2)
plt.semilogx(w1, phase1)
plt.ylabel('Fase [deg]')
plt.xlabel('Frequência [rad/s]')
plt.grid(True, which="both", ls="-")
plt.savefig('bode_surge.png')

# Plot Pitch
plt.figure(figsize=(8, 6))
plt.subplot(2, 1, 1)
plt.semilogx(w2, mag2)
plt.title('Diagrama de Bode: Dinâmica de Arfagem (Pitch)')
plt.ylabel('Magnitude [dB]')
plt.grid(True, which="both", ls="-")
plt.subplot(2, 1, 2)
plt.semilogx(w2, phase2)
plt.ylabel('Fase [deg]')
plt.xlabel('Frequência [rad/s]')
plt.grid(True, which="both", ls="-")
plt.savefig('bode_pitch.png')

# Poles analysis
eigenvalues = np.linalg.eigvals(A)
print("Eigenvalues:")
print(eigenvalues)
print(f"Natural Freq (approx): {np.sqrt(K_p/J_y)}")
