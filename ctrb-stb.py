import numpy as np
from scipy.linalg import schur

def controllability(A, B):
    n = A.shape[0]

    #Compute controllability matrix C = [B AB A^2B ... A^n-1B] 
    C = B
    for i in range(1, n):
        term = np.linalg.matrix_power(A, i) @ B
        C = np.hstack((C, term))

    rankC = np.linalg.matrix_rank(C)

    return print("System is fully Controllable") if rankC == n else print("System is NOT fully Controllable")

def eigenval(A):
    #Schur Triangularization on A
    T, Z = schur(A, output='real')

    #Upper Triangular Matrix
    print("\nSchur triangular matrix")
    print(np.round(T, 4))

    eigen_val = np.diag(T)
    print("\nReal components of system eigenvalues")
    print(np.round(eigen_val, 4))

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

if __name__ == "__main__":
    controllability(A, B)
    eigenval(A)