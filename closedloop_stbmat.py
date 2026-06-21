import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt

# Boeing 747 State Matrices (M = 0.25, sea level)

A = np.array([
    [-0.0212,  0.0466,  0.0000, -0.1153],
    [-0.2229, -0.5839,  0.9404,  0.0000],
    [ 0.0150, -0.5031, -0.5015,  0.0000],
    [ 0.0000,  0.0000,  1.0000,  0.0000]
])

B = np.array([
    [ 0.0000],
    [-0.0340],
    [-0.5746],
    [ 0.0000]
])

C = np.eye(4)
D = np.zeros((4, 1))

# Target Poles
p_sp1 = -0.5515 + 0.6880j
p_sp2 = -0.5515 - 0.6880j
p_ph1 = -0.1000 + 0.1339j  # Surgically shifted deeper into the left-half plane
p_ph2 = -0.1000 - 0.1339j

target_poles = [p_sp1, p_sp2, p_ph1, p_ph2]

# Feedback Gain Matrix K
# Eigenvalues of K are the target poles
fsf = signal.place_poles(A, B, target_poles)
K = fsf.gain_matrix

print("Calculated Gain Matrix (K):")
print(np.round(K, 4))

A_closed = A - (B @ K)

sys_open   = signal.StateSpace(A, B, C, D)
sys_closed = signal.StateSpace(A_closed, B, C, D)

# Simulate for 120 seconds to see the Phugoid dynamics
t = np.linspace(0, 120, 2000)
t, y_open   = signal.step(sys_open, T=t)
t, y_closed = signal.step(sys_closed, T=t)

# Extract Velocity and Pitch Angle
u_open, theta_open = y_open[:, 0], y_open[:, 3]
u_closed, theta_closed = y_closed[:, 0], y_closed[:, 3]

fig, axs = plt.subplots(2, 1, figsize=(10, 8))
fig.suptitle('Open-Loop vs. Closed-Loop (Full-State Feedback)', fontsize=16)

# Velocity Plot
axs[0].plot(t, u_open, 'r--', label='Open-Loop (Natural 747)', linewidth=2)
axs[0].plot(t, u_closed, 'g-', label='Closed-Loop (Feedback Active)', linewidth=2)
axs[0].set_title('Non-dimensional Velocity (u/u0)')
axs[0].set_ylabel('Velocity Change')
axs[0].grid(True)
axs[0].legend()

# Pitch Angle Plot
axs[1].plot(t, theta_open, 'r--', label='Open-Loop (Natural 747)', linewidth=2)
axs[1].plot(t, theta_closed, 'g-', label='Closed-Loop (Feedback Active)', linewidth=2)
axs[1].set_title('Pitch Angle (\u03B8)')
axs[1].set_xlabel('Time (seconds)')
axs[1].set_ylabel('Radians')
axs[1].grid(True)
axs[1].legend()

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('B747_Closed_Loop_Comparison.png', dpi=300)