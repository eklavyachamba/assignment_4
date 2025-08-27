#Name- Eklavya Chauhan
#Roll No- 2311067
#Assignment 4
#Ques 1
import math
from mylib import Cholesky   # import your class from mylib

# Load system from file
solver = Cholesky("matrix1.txt")

# Compute L using your class function
L = solver._cholesky_factor()
A = solver.coeffs
n = solver.n

with open("output1.txt", "w") as f:
    f.write("=== Verification of Cholesky decomposition formulas ===\n\n")
    for i in range(n):
        # verify diagonal element formula
        lhs = L[i][i]
        rhs = math.sqrt(A[i][i] - sum(L[i][k]**2 for k in range(i)))
        status = "Matched" if math.isclose(lhs, rhs, rel_tol=1e-6) else "Mismatch"
        f.write(f"L[{i},{i}] = {lhs:.6f}, Formula = {rhs:.6f}, Match = {status}\n")
        
        # verify off-diagonal elements
        for j in range(i):
            lhs = L[i][j]
            rhs = (A[i][j] - sum(L[i][k]*L[j][k] for k in range(j))) / L[j][j]
            status = "Matched" if math.isclose(lhs, rhs, rel_tol=1e-6) else "Mismatch"
            f.write(f"L[{i},{j}] = {lhs:.6f}, Formula = {rhs:.6f}, Match = {status}\n")

    f.write("\n=== Solution of Ax = b using Cholesky decomposition ===\n\n")
    x = solver.solve()
    for i, val in enumerate(x, start=1):
        f.write(f"x{i} = {val:.6f}\n")

#Ques 2
from mylib import Jacobi

def verify_formula(A, b, old_x, new_x, k, log): # Verify Jacobi formula for each variable
    n = len(A)
    for i in range(n):
        s = 0.0
        for j in range(n):
            if j != i:
                s += A[i][j] * old_x[j]
        rhs_val = (b[i] - s) / A[i][i]
        ok = abs(new_x[i] - rhs_val) < 1e-12
        log.append(f"Iteration {k}, x{i+1}: computed={new_x[i]:.8f}, rhs={rhs_val:.8f}, match={ok}")

# --- Setup ---
solver = Jacobi("matrix1.txt", tol=1e-6, max_iter=1000) # Load matrix from file
x_old = [0.0 for _ in range(solver.n)] # initial guess

iterations = [[0] + x_old[:]]  # store iter no. and vector
verification_log = []

k = 0
while True: # Main iteration loop
    k += 1
    x_new = solver.step(x_old)

    # verify formula at this step
    verify_formula(solver.A, solver.b, x_old, x_new, k, verification_log) # log verification

    iterations.append([k] + x_new[:]) # store iter no. and vector

    # check convergence
    diff = max(abs(x_new[i] - x_old[i]) for i in range(solver.n))
    if diff < solver.tol or k >= solver.max_iter:
        break
    x_old = x_new

final_sol = x_new[:]

# residual norm
resid = []
for i in range(solver.n): # compute residual vector
    s = sum(solver.A[i][j] * final_sol[j] for j in range(solver.n))
    resid.append(s - solver.b[i])
res_norm = math.sqrt(sum(r*r for r in resid))

# --- Write to file ---
with open("output2.txt", "w") as f: #
    f.write("=== Formula Verification ===\n\n")
    for line in verification_log:
        f.write(line + "\n")

    f.write("\n=== Iteration Table ===\n")
    # proper header
    header = "Iter " + "".join([f"{'x'+str(i+1):>12}" for i in range(solver.n)]) + "\n"
    f.write(header)
    f.write("-" * (len(header) - 1) + "\n")

    for row in iterations:
        f.write(f"{row[0]:>4} " + "".join(f"{val:12.6f}" for val in row[1:]) + "\n")

    f.write("\n=== Final Solution ===\n\n")
    for i, val in enumerate(final_sol, 1):
        f.write(f"x{i} = {val:.10f}\n")

    f.write(f"\nTotal Iterations: {k}\n")
    f.write(f"Residual Norm: {res_norm:.4e}\n")
