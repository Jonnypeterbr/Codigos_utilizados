import numpy as np
import matplotlib.pyplot as plt

# --- 1. SYSTEM PARAMETERS (REMUS 100) ---
# Values taken from Table 2.1 [cite: 577] and Appendix B.2
params = {
    'm': 37.0,        # Mass (kg)
    'I': 0.98,        # Moment of Inertia y-axis (kg*m^2)
    'rho': 1025.0,    # Seawater density (kg/m^3)
    'g': 9.81,        # Gravity (m/s^2)

    # Geometry (Ellipsoid Approximation)
    'a': 0.80,        # Semi-axis longitudinal (m)
    'b': 0.095,       # Semi-axis radial (m)
    'S': 0.020,       # Foil area (m^2)
    'c': 0.10,        # Chord (m)
    'AR': 2.0,        # Aspect Ratio
    'e': 0.90,        # Efficiency factor
    'l': 0.20,        # Distance foil-CG (m)

    # Hydrodynamics
    'C_D0': 0.20,     # Parasitic drag coeff
    'ch': 90.0,       # Linear heave damping (N*s/m)
    'cp': 1.5,        # Pitch damping (N*m*s/rad)

    # Hydrostatics
    'V_disp': 0.0361,  # Displaced Volume (m^3)
    'A_wp': 0.02835,  # Waterplane area (m^2)
    'GM_L': 0.21,     # Longitudinal Metacenter (m)
}

# --- CALCULATED PARAMETERS ---

# 1. Lift Slope (a_L) - Eq 2.11 [cite: 657]
params['a_L'] = (2 * np.pi * params['AR']) / (2 + params['AR'] * params['e'])

# 2. Hydrostatic Stiffness
# Kh = rho * g * A_wp (Eq 2.23 [cite: 700])
params['Kh'] = params['rho'] * params['g'] * params['A_wp']

# Kp = rho * g * V_disp * GM_L (Eq 2.28 [cite: 723])
params['Kp'] = params['rho'] * params['g'] * params['V_disp'] * params['GM_L']

# 3. Added Masses (Ellipsoid approximations)
# ma_w (Heave) - Eq 2.33 [cite: 739]
params['ma_w'] = params['rho'] * (4/3) * np.pi * params['a'] * params['b']**2

# Ia (Pitch Inertia) - Eq 2.36 [cite: 749]
params['Ia'] = params['rho'] * (4/15) * np.pi * params['a']**3 * params['b']**2

# ma_u (Surge) - Eq 2.34 [cite: 742]
# Using approximation for slender body (approx 10% of mass) as factor gamma is not explicit
params['ma_u'] = 0.1 * params['m']

# --- 2. NON-LINEAR DYNAMICS FUNCTION ---


def system_dynamics(t, x_state, u_control, p):
    """
    Implements equations 2.10 to 2.14 [cite: 759-767]
    State: x = [u, w, z, theta, psi]
    """
    u, w, z, theta, psi = x_state
    u1, u2 = u_control  # u1 = Thrust, u2 = Wave Disturbance

    # Unpack parameters
    m = p['m']
    ma_u, ma_w = p['ma_u'], p['ma_w']
    I, Ia = p['I'], p['Ia']
    rho, S = p['rho'], p['S']
    C_D0, a_L = p['C_D0'], p['a_L']
    AR, e = p['AR'], p['e']
    Kh, ch = p['Kh'], p['ch']
    Kp, cp = p['Kp'], p['cp']
    l_arm = p['l']

    # Helper term for Induced Drag
    # D_ind coefficient from Eq 2.16 [cite: 675]
    K_ind = (a_L**2) / (np.pi * AR * e)

    # --- Forces Calculation ---

    # Lift (Eq 2.12 [cite: 661])
    # Note: Using u**2 * theta - u*w
    Lift = 0.5 * rho * S * a_L * (u**2 * theta - u * w)

    # Drag (Eq 2.17 [cite: 679])
    # D = D_parasitic + D_induced
    Drag = 0.5 * rho * S * (C_D0 * u * np.abs(u) + K_ind * (u*theta - w)**2)

    # --- Equations of Motion ---

    # 1. Surge Dynamics (Eq 2.10 [cite: 759])
    u_dot = (u1 - Drag + u2 - m * psi * w) / (m + ma_u)

    # 2. Heave Dynamics (Eq 2.11 [cite: 761])
    # Note: The PDF writes Lift explicitly in the eq, we use the pre-calced Lift variable
    w_dot = (-Kh * z - ch * w + Lift) / (m + ma_w)

    # 3. Pitch Dynamics (Eq 2.14 [cite: 767])
    # Note: Includes moment from Lift (l * L)
    psi_dot = (-Kp * theta - cp * psi - l_arm * Lift) / (I + Ia)

    # 4. Kinematics (Eq 2.12, 2.13 [cite: 762-764])
    z_dot = w
    theta_dot = psi

    return np.array([u_dot, w_dot, z_dot, theta_dot, psi_dot])

# --- 3. RK4 INTEGRATOR ---


def rk4_step(func, t, x, dt, u_input, p):
    k1 = func(t, x, u_input, p)
    k2 = func(t + 0.5*dt, x + 0.5*dt*k1, u_input, p)
    k3 = func(t + 0.5*dt, x + 0.5*dt*k2, u_input, p)
    k4 = func(t + dt, x + dt*k3, u_input, p)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

# --- 4. SIMULATION LOOP ---


# Time settings
dt = 0.01
t_end = 20.0
time_steps = np.arange(0, t_end, dt)
n_steps = len(time_steps)

# Initial Conditions (Example: Cruise speed 1.5 m/s, slight pitch 0.1 rad)
x0 = np.array([1.5, 0.0, 0.0, 0.1, 0.0])  # [u, w, z, theta, psi]

# Calculate Trim Thrust (Propulsion needed to maintain 1.5 m/s)
# At equilibrium (theta=0, w=0), Thrust = Drag = 0.5*rho*S*CD0*u^2
u_trim = 1.5
thrust_trim = 0.5 * params['rho'] * params['S'] * params['C_D0'] * u_trim**2
print(f"Thrust required for {u_trim} m/s: {thrust_trim:.2f} N")

# Inputs: Constant Thrust, No Wave
u_control = [thrust_trim, 0.0]

# Arrays to store results
results = np.zeros((n_steps, 5))
results[0] = x0

print("Starting Simulation...")
for i in range(n_steps - 1):
    t_current = time_steps[i]
    x_current = results[i]

    # Numerical Integration Step
    x_next = rk4_step(system_dynamics, t_current,
                      x_current, dt, u_control, params)

    results[i+1] = x_next

print("Simulation Complete.")

# --- 5. PLOTTING ---
u_res = results[:, 0]
w_res = results[:, 1]
z_res = results[:, 2]
theta_res = results[:, 3]
psi_res = results[:, 4]

fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

# Surge
axs[0].plot(time_steps, u_res, 'b')
axs[0].set_ylabel('Surge Velocity u [m/s]')
axs[0].set_title('REMUS 100 Non-Linear Response (Initial Pitch = 0.1 rad)')
axs[0].grid(True)

# Heave/Depth
axs[1].plot(time_steps, z_res, 'g', label='Depth z')
axs[1].plot(time_steps, w_res, 'g--', alpha=0.5, label='Heave Vel w')
axs[1].set_ylabel('Vertical [m, m/s]')
axs[1].legend()
axs[1].grid(True)

# Pitch
axs[2].plot(time_steps, np.degrees(theta_res), 'r', label='Pitch deg')
axs[2].set_ylabel('Pitch Angle [deg]')
axs[2].set_xlabel('Time [s]')
axs[2].legend()
axs[2].grid(True)

plt.tight_layout()
plt.show()
