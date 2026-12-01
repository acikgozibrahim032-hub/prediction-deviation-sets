import numpy as np

# 1. Circle Doubling Map: Phi(x) = 2x mod 1
x = np.linspace(0.0, 1.0, 1_000_000, endpoint=False)
Phi = lambda z: (2.0 * z) % 1.0
Phi_x = Phi(x)

print("Doubling Map Verification (N = 1,000,000):")
for eps0 in [1e-3, 5e-4, 1e-4, 5e-5, 1e-5]:
    eps = 1.5 * np.sqrt(3.0) * eps0
    eta, eta_low = 5.0 * eps, 2.0 * eps
    f = lambda z: (4.0 * z + eps0 * np.sin(2.0 * np.pi * z)) % 1.0
    d0 = (f(x) - Phi(x)) % 1.0
    d1 = (f(Phi_x) - Phi(Phi_x)) % 1.0
    ex = np.minimum(d0, 1.0 - d0)
    ePhix = np.minimum(d1, 1.0 - d1)
    A, Phi_inv_A = (ex > eta), (ePhix > eta)
    mu_A = np.mean(A)
    beta = np.mean((ex > eta_low) & (ex <= eta))
    sym = np.mean(A ^ Phi_inv_A)
    print(f"eps0={eps0:.0e} | mu(D_eta)={mu_A:.6f} | strip={beta:.6f} | change={sym:.6f} <= {2*beta:.6f}")

# 2. Henon Map Attractor Check
a, b = 1.4, 0.3
xs, ys = np.zeros(50_000), np.zeros(50_000)
cx, cy = 0.1, 0.1
for i in range(51_000):
    nx, ny = 1.0 - a * cx * cx + cy, b * cx
    cx, cy = nx, ny
    if i >= 1_000:
        xs[i - 1_000], ys[i - 1_000] = cx, cy
print(f"Henon attractor sampled: {len(xs)} points, x in [{xs.min():.2f}, {xs.max():.2f}]")
