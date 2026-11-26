#!/usr/bin/env python3
"""Independent checks for the dense/MPS QuAPI experiment reference."""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from quapi_reference import QuAPI, bath_eta, np, expm


def paths(h, eta, K, n):
    half = expm(-0.5j * h * np.array([[0.31, 0.73], [0.73, -0.31]]))
    u = half @ half
    rho = np.array([[0.6, 0.12 + 0.09j], [0.12 - 0.09j, 0.4]])
    initial = half @ rho @ half.conj().T
    r = np.zeros((2, 2), complex)
    w = np.array([0.2, 1.1])
    for p in itertools.product(range(4), repeat=n):
        z = initial[p[0] // 2, p[0] % 2]
        for j, x in enumerate(p):
            if j:
                z *= u[x // 2, p[j - 1] // 2] * u[x % 2, p[j - 1] % 2].conjugate()
            for k, y in enumerate(p[: j + 1]):
                lag = j - k
                if K and lag >= K:
                    continue
                z *= np.exp(
                    -(w[x // 2] - w[x % 2])
                    * (eta[lag] * w[y // 2] - eta[lag].conjugate() * w[y % 2])
                )
        r[p[-1] // 2, p[-1] % 2] += z
    return half @ r @ half.conj().T


for K in (0, 1, 3, 5):
    h = 0.13
    eta = bath_eta(h, 6)
    args = dict(
        epsilon=0.31,
        delta=0.73,
        rho=np.array([[0.6, 0.12 + 0.09j], [0.12 - 0.09j, 0.4]]),
        coupling=(0.2, 1.1),
    )
    dense = QuAPI(h, eta, K, dense=True, **args)
    mps = QuAPI(h, eta, K, tol=1e-13, **args)
    for n in range(1, 6):
        a = dense.step()
        b = mps.step()
        truth = paths(h, eta, K, n)
        assert np.linalg.norm(a - truth) < 2e-12
        assert np.linalg.norm(b - truth) < 2e-12
print(
    "PASS: independent exhaustive paths versus dense and MPS QuAPI, full/finite memory, asymmetric coupling"
)
for K in (0, 1, 4):
    h = 0.1
    eta = bath_eta(h, 20)
    mps = QuAPI(h, eta, K, epsilon=0.23, delta=0, rho=np.ones((2, 2)) * 0.5, tol=1e-13)
    for n in range(1, 21):
        a = mps.step()
        lag = min(n, K) if K else n
        phase = n * eta[0] + sum((n - l) * eta[l] for l in range(1, lag))
        z = 0.5 * np.exp(-4 * phase.real - 2j * 0.23 * n * h)
        assert np.linalg.norm(a - np.array([[0.5, z], [z.conjugate(), 0.5]])) < 2e-12
print("PASS: analytic pure dephasing, including memory expiration")
# Independent finite oscillator Hamiltonian, including noncommuting system motion.
nb = 8
g = 0.25
omega = 1.3
hs = np.array([[0.3, 0.8], [0.8, -0.3]])
ws = np.diag([1.0, -1.0])
rho = np.array([[0.6, 0.12 + 0.09j], [0.12 - 0.09j, 0.4]])
b = np.diag(g * np.sqrt(np.arange(1, nb)), 1)
hb = np.diag(omega * np.arange(nb))
vac = np.zeros((nb, nb))
vac[0, 0] = 1
H = np.kron(hs, np.eye(nb)) + np.kron(np.eye(2), hb) + np.kron(ws, b + b.T)
U = expm(-0.4j * H)
truth = np.trace(
    (U @ np.kron(rho, vac) @ U.conj().T).reshape(2, nb, 2, nb), axis1=1, axis2=3
)
errs = []
for n in (4, 8, 16):
    h = 0.4 / n
    eta = np.array(
        [
            g
            * g
            * ((1 - np.cos(omega * h)) - 1j * (omega * h - np.sin(omega * h)))
            / omega**2
        ]
        + [
            4
            * g
            * g
            * (np.sin(omega * h / 2) / omega) ** 2
            * np.exp(-1j * omega * l * h)
            for l in range(1, n)
        ]
    )
    mps = QuAPI(h, eta, 0, epsilon=0.3, delta=0.8, rho=rho, tol=1e-12)
    for _ in range(n):
        a = mps.step()
    errs.append(np.linalg.norm(a - truth))
order = np.log2(errs[1] / errs[2])
assert 1.8 < order < 2.2
print("QuAPI oscillator errors:", errs, "observed order:", order)
