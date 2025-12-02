import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. SYSTEM CONFIGURATION (REMUS-100 Data)
# ==========================================
# Parameters based on Table 2.1 [cite: 141-142]
p = {
    'm': 37.0, 'I': 0.98, 'rho': 1025.0, 'g': 9.81,
    'a': 0.80, 'b': 0.095, 'S': 0.020, 'c': 0.10,
    'AR': 2.0, 'e': 0.90, 'l': 0.20,
    'C_D0': 0.20, 'ch': 90.0, 'cp': 1.5,
    'V_disp': 0.0361, 'A_wp': 0.02835, 'GM_L': 0.21,
}

# Calculated parameters based on Equations 2.11, 2.23, 2.28, 2.33, 2.36
p['a_L'] = (2 * np.pi * p['AR']) / (2 + p['AR'] * p['e'])
p['Kh'] = p['rho'] * p['g'] * p['A_wp']
p['Kp'] = p['rho'] * p['g'] * p['V_disp'] * p['GM_L']
p['ma_w'] = p['rho'] * (4/3) * np.pi * p['a'] * p['b']**2
p['Ia'] = p['rho'] * (4/15) * np.pi * p['a']**3 * p['b']**2
p['ma_u'] = 0.1 * p['m']  # Approx added mass surge
p['Mu'] = p['m'] + p['ma_u']
p['Mw'] = p['m'] + p['ma_w']
p['Jy'] = p['I'] + p['Ia']
p['Lambda'] = 0.5 * p['rho'] * p['S'] * p['a_L']

# ==========================================
# 2. DYNAMIC MODELS
# ==========================================


def nonlinear_dynamics(t, x, u_inputs, p):
    """ Non-Linear Equations (Eq 2.10 - 2.14) """
    u, w, z, theta, psi = x
    u1, u2 = u_inputs  # u1=Thrust, u2=Disturbance

    # Calculate Forces
    Lift = 0.5 * p['rho'] * p['S'] * p['a_L'] * (u**2 * theta - u * w)
    term_induced = (p['a_L']**2) / (np.pi * p['AR'] * p['e'])
    Drag = 0.5 * p['rho'] * p['S'] * \
        (p['C_D0']*u*np.abs(u) + term_induced*(u*theta - w)**2)

    # Equations of Motion
    u_dot = (u1 - Drag + u2 - p['m'] * psi * w) / p['Mu']
    w_dot = (-p['Kh'] * z - p['ch'] * w + Lift) / p['Mw']
    psi_dot = (-p['Kp'] * theta - p['cp'] * psi - p['l'] * Lift) / p['Jy']

    return np.array([u_dot, w_dot, w, psi, psi_dot])


def linear_dynamics(t, x_dev, u_dev, A, B):
    """ Linearized Model (Eq B.3) """
    u_vec = np.array([[u_dev]])
    return A @ x_dev + (B @ u_vec).flatten()


def get_linear_matrices(u_bar, p):
    """ Constructs Jacobian Matrices A and B """
    A = np.zeros((5, 5))
    A[0, 0] = -(p['rho']*p['S']*p['C_D0']*u_bar)/p['Mu']
    A[1, 1] = -(p['ch'] + p['Lambda']*u_bar)/p['Mw']
    A[1, 2] = -p['Kh']/p['Mw']
    A[1, 3] = (p['Lambda']*u_bar**2)/p['Mw']
    A[2, 1] = 1.0
    A[3, 4] = 1.0
    A[4, 1] = (p['l']*p['Lambda']*u_bar)/p['Jy']
    A[4, 3] = -(p['Kp'] + p['l']*p['Lambda']*u_bar**2)/p['Jy']
    A[4, 4] = -p['cp']/p['Jy']

    B = np.zeros((5, 1))
    B[0, 0] = 1.0/p['Mu']
    return A, B


def rk4_step(func, t, x, dt, args):
    k1 = func(t, x, *args)
    k2 = func(t + 0.5*dt, x + 0.5*dt*k1, *args)
    k3 = func(t + 0.5*dt, x + 0.5*dt*k2, *args)
    k4 = func(t + dt, x + dt*k3, *args)
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

# ==========================================
# 3. SIMULATION MANAGER
# ==========================================


def run_simulation(scenario_name, duration=20.0):
    dt = 0.01
    time = np.arange(0, duration, dt)
    n = len(time)

    # Equilibrium Setup
    u_bar = 1.5
    thrust_bar = 0.5 * p['rho'] * p['S'] * p['C_D0'] * u_bar**2
    A_mat, B_mat = get_linear_matrices(u_bar, p)

    # Default Initial Conditions
    # [u, w, z, theta, psi]
    x_nl = np.array([u_bar, 0.0, 0.0, 0.0, 0.0])
    x_lin = np.zeros(5)  # Deviation state

    # Storage
    hist_nl = np.zeros((n, 5))
    hist_lin = np.zeros((n, 5))

    print(f"Running {scenario_name}...")

    for i in range(n):
        t = time[i]

        # --- SCENARIO LOGIC ---
        u1_in = thrust_bar
        u2_in = 0.0
        u_dev_in = 0.0

        if scenario_name == "Step Thrust":
            # Scenario 1: 10% Step Input in Thrust
            # 1. Define the small "realism" angle (0.1 degrees)
            delta = 0.10 * thrust_bar
            u1_in = thrust_bar + delta
            u_dev_in = delta

        elif scenario_name == "Wave Disturbance":
            # Scenario 2: Wave Pulse (20N) between t=5 and t=7
            # 1. Define the small "realism" angle (0.1 degrees)
            theta_small = np.radians(0.1)

            # 2. Only apply this INITIAL condition at the very first step (i == 0)
            if i == 0:
                # Non-Linear uses ABSOLUTE values: [u_bar, 0, 0, theta, 0]
                x_nl[3] = theta_small

                # Linear uses DEVIATION values: [0, 0, 0, theta, 0]
                # (Since equilibrium theta is 0, deviation = theta_small - 0)
                x_lin[3] = theta_small

            if 5.0 <= t <= 7.0:
                u2_in = 20.0
            # Note: u2 is NOT an input to the Linear B matrix in this simplified B (only B_u1).
            # We add it directly to surge equation for Non-linear.
            # For Linear, u2 acts as a disturbance on u_dot.
            # Ideally, B would have a second column. For simplicity, we add it manually to linear step here:
            # dx = Ax + Bu + [u2/Mu, 0, 0, 0, 0]
            pass

        elif scenario_name == "Pitch Recovery":
            # Scenario 3: Initial Pitch = 10 deg
            if i == 0:
                theta_0 = np.radians(10.0)
                x_nl[3] = theta_0
                x_lin[3] = theta_0

        # Store
        hist_nl[i] = x_nl
        hist_lin[i] = x_lin + np.array([u_bar, 0, 0, 0, 0])

        # Integrate Non-Linear
        x_nl = rk4_step(nonlinear_dynamics, t, x_nl, dt, ([u1_in, u2_in], p))

        # Integrate Linear
        # For Wave scenario, we need to manually inject disturbance since our B matrix is 5x1 (only u1)
        if scenario_name == "Wave Disturbance" and u2_in != 0:
            # Manual Euler step for disturbance injection in Linear model
            x_lin[0] += (u2_in / p['Mu']) * dt

        # Standard Linear Step
        x_lin = rk4_step(linear_dynamics, t, x_lin,
                         dt, (u_dev_in, A_mat, B_mat))

    return time, hist_nl, hist_lin


# ==========================================
# 4. RUN ALL SCENARIOS & PLOT
# ==========================================
scenarios = ["Step Thrust", "Wave Disturbance", "Pitch Recovery"]
fig, axes = plt.subplots(3, 3, figsize=(15, 10), constrained_layout=True)

for idx, scen in enumerate(scenarios):
    t, res_nl, res_lin = run_simulation(scen)

    # Col 0: Surge
    axes[idx, 0].plot(t, res_nl[:, 0], 'b-', linewidth=2, label='Non-Linear')
    axes[idx, 0].plot(t, res_lin[:, 0], 'c--', linewidth=2, label='Linearized')
    axes[idx, 0].set_ylabel(f'{scen}\nSurge u [m/s]')
    axes[idx, 0].grid(True)
    if idx == 0:
        axes[idx, 0].legend()

    # Col 1: Heave/Depth
    axes[idx, 1].plot(t, res_nl[:, 2], 'g-', linewidth=2)
    axes[idx, 1].plot(t, res_lin[:, 2], 'y--', linewidth=2)
    axes[idx, 1].set_ylabel('Depth z [m]')
    axes[idx, 1].grid(True)

    # Col 2: Pitch
    axes[idx, 2].plot(t, np.degrees(res_nl[:, 3]), 'r-', linewidth=2)
    axes[idx, 2].plot(t, np.degrees(res_lin[:, 3]), 'm--', linewidth=2)
    axes[idx, 2].set_ylabel('Pitch [deg]')
    axes[idx, 2].grid(True)

axes[2, 1].set_xlabel('Time [s]')
plt.suptitle("Comparison of Linear vs Non-Linear Model Responses (Section 3.3)")
plt.show()
