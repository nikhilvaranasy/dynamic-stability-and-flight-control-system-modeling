import numpy as np
import scipy.linalg as la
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

# Output Matrix C - Velocity, AoA, Pitch rate, Pitch angle
C = np.eye(4)
D = np.zeros((4, 1))

eigenvalues = la.eigvals(A)
print("Complex Poles")
for i, pole in enumerate(eigenvalues):
    sigma = np.real(pole)
    omega = np.imag(pole)
    wn = np.sqrt(sigma**2 + omega**2)
    zeta = -sigma / wn
    print(f"Pole {i+1} - {np.round(pole, 4)}")
    print(f"Damping Ratio - {np.round(zeta, 4)}")
    print(f"Natural Frequency - {np.round(wn, 4)} rad/s\n")

sys = signal.StateSpace(A, B, C, D)

t = np.linspace(0, 120, 2000)
t, y = signal.step(sys, T=t)

u_velocity = y[:, 0]
alpha      = y[:, 1]
q_rate     = y[:, 2]
theta      = y[:, 3]

# Plot responses
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Boeing 747 Full State Response to Elevator Step Input', fontsize=16)

axs[0, 0].plot(t, u_velocity, 'b', linewidth=2)
axs[0, 0].set_title('Non-dimensional Velocity (u/u0)')
axs[0, 0].set_ylabel('Velocity Change')
axs[0, 0].grid(True)

axs[0, 1].plot(t, alpha, 'r', linewidth=2)
axs[0, 1].set_title('Angle of Attack (alpha)')
axs[0, 1].set_ylabel('Radians')
axs[0, 1].grid(True)

axs[1, 0].plot(t, q_rate, 'g', linewidth=2)
axs[1, 0].set_title('Pitch Rate (q)')
axs[1, 0].set_xlabel('Time (seconds)')
axs[1, 0].set_ylabel('Radians/second')
axs[1, 0].grid(True)

axs[1, 1].plot(t, theta, 'purple', linewidth=2)
axs[1, 1].set_title('Pitch Angle (qdot)')
axs[1, 1].set_xlabel('Time (seconds)')
axs[1, 1].set_ylabel('Radians')
axs[1, 1].grid(True)

plt.show()

eigvals = la.eigvals(A)
for lam in eigvals:
    sigma = lam.real
    if sigma < 0:
        t_settle = 4 / abs(sigma)
        print(f"λ = {lam:.4f}  →  τ = {1/abs(sigma):.2f}s, settling time (2%) ≈ {t_settle:.2f}s")
    else:
        print(f"λ = {lam:.4f}  →  UNSTABLE mode, never settles")

