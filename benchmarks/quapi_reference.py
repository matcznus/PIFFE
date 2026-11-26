#!/usr/bin/env python3
"""Independent QuAPI augmented-density propagation, dense or SVD-compressed.

Every retained pair factor is exponential. Compression only changes the tensor
representation and is controlled separately from time and memory cutoffs.
No code from the C++ auxiliary recurrence is used here.
"""

import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from scipy.linalg import expm, svd, qr


def bath_eta(h, count, xi=0.8, beta=5.0, omega_c=2.5, omega_max=10.0, modes=400):
    f = -np.expm1(-omega_max / omega_c)
    w = -omega_c * np.log1p(-f * np.arange(1, modes + 1) / modes)
    w[-1] = omega_max
    b = 0.5 * xi * omega_c * f * w / modes
    a = b / np.tanh(0.5 * beta * w)
    x = w * h
    xm = np.where(
        abs(x) < 0.01, x**3 * (1 / 6 - x * x / 120 + x**4 / 5040), x - np.sin(x)
    )
    eta = np.empty(count, dtype=complex)
    eta[0] = np.sum(a * 2 * np.sin(x / 2) ** 2 / w**2 - 1j * b * xm / w**2)
    kernel = 4 * np.sin(x / 2) ** 2 / w**2
    for lag in range(1, count):
        eta[lag] = np.sum(kernel * (a * np.cos(lag * x) - 1j * b * np.sin(lag * x)))
    return eta


class QuAPI:
    def __init__(
        self,
        h,
        eta,
        memory,
        epsilon=0.0,
        delta=1.0,
        rho=None,
        coupling=(1.0, -1.0),
        tol=1e-11,
        max_bond=512,
        dense=False,
    ):
        self.h = h
        self.eta = np.asarray(eta)
        self.memory = memory
        self.tol = tol
        self.max_bond = max_bond
        self.dense = dense
        if memory == 1:
            self.eta = np.r_[self.eta[:1], 0j]
        self.half = expm(-0.5j * h * np.array([[epsilon, delta], [delta, -epsilon]]))
        u = self.half @ self.half
        self.rho = (
            np.diag([1.0, 0.0]).astype(complex)
            if rho is None
            else np.asarray(rho, dtype=complex)
        )
        self.initial = (self.half @ self.rho @ self.half.conj().T).reshape(4)
        self.transfer = np.einsum("ab,cd->acbd", u, u.conj()).reshape(4, 4)
        wa = np.repeat(coupling, 2)
        wb = np.tile(coupling, 2)
        self.factors = np.exp(
            -(wa - wb)[None, :, None]
            * (
                self.eta[:, None, None] * wa[None, None, :]
                - self.eta.conj()[:, None, None] * wb[None, None, :]
            )
        )
        self.self_factor = np.diag(self.factors[0])
        self.n = 0
        self.max_used_bond = 1
        self.max_relative_discard = 0.0
        self.mps = []
        self.adt = None

    def compress(self):
        # Right-canonicalize before truncating: singular values then measure
        # the full augmented density's Frobenius error across each cut.
        a = self.mps
        for j in range(len(a) - 1, 0, -1):
            l, p, r = a[j].shape
            q, rmat = qr(a[j].reshape(l, p * r).T, mode="economic", check_finite=False)
            a[j] = q.T.reshape(q.shape[1], p, r)
            a[j - 1] = np.tensordot(a[j - 1], rmat.T, axes=(2, 0))
        for j in range(len(a) - 1):
            l, p, r = a[j].shape
            u, s, vh = svd(
                a[j].reshape(l * p, r),
                full_matrices=False,
                check_finite=False,
                lapack_driver="gesdd",
            )
            tails = np.r_[np.cumsum((s[::-1] ** 2))[::-1], 0.0]
            possible = np.flatnonzero(tails <= self.tol**2 * tails[0])
            rank = max(1, int(possible[0]))
            if rank > self.max_bond:
                raise RuntimeError(
                    f"Required bond {rank} exceeds max_bond={self.max_bond}"
                )
            self.max_relative_discard = max(
                self.max_relative_discard,
                float(np.sqrt(tails[rank] / tails[0])) if tails[0] else 0.0,
            )
            self.max_used_bond = max(self.max_used_bond, rank)
            a[j] = u[:, :rank].reshape(l, p, rank)
            a[j + 1] = np.tensordot(s[:rank, None] * vh[:rank], a[j + 1], axes=(1, 0))

    def step(self):
        if not self.n:
            first = self.initial * self.self_factor
            if self.dense:
                self.adt = first
            else:
                self.mps = [first.reshape(1, 4, 1)]
        elif self.dense:
            old = self.adt
            length = old.ndim
            new = old[..., None] * self.self_factor
            for j in range(length):
                factor = self.factors[length - j].T
                if j == length - 1:
                    factor = factor * self.transfer.T
                shape = [1] * (length + 1)
                shape[j] = 4
                shape[-1] = 4
                # Every dense entry is retained. Reuse the expanded buffer
                # instead of allocating a second copy for each pair factor.
                new *= factor.reshape(shape)
            if self.memory and new.ndim > max(1, self.memory - 1):
                # All reads of the old history are complete. Its allocation
                # has exactly the shape of the reduced sliding window.
                np.sum(new, axis=0, out=old)
                new = old
            self.adt = new
        else:
            length = len(self.mps)
            updated = []
            for j, a in enumerate(self.mps):
                factor = self.factors[length - j]
                if j == length - 1:
                    factor = factor * self.transfer
                l, p, r = a.shape
                if j == 0:
                    out = (a[:, :, :, None] * factor.T[None, :, None, :]).reshape(
                        1, 4, r * 4
                    )
                else:
                    out = np.zeros((l * 4, 4, r * 4), dtype=complex)
                    for x in range(4):
                        out[x::4, :, x::4] = a * factor[x][None, :, None]
                updated.append(out)
            updated.append((np.eye(4) * self.self_factor[:, None]).reshape(4, 4, 1))
            if self.memory and len(updated) > max(1, self.memory - 1):
                left = updated.pop(0).sum(axis=1)[0]
                updated[0] = np.tensordot(left, updated[0], axes=(0, 0))[None, :, :]
            self.mps = updated
            self.compress()
        self.n += 1
        if self.dense:
            r = self.adt.sum(axis=tuple(range(self.adt.ndim - 1)))
        else:
            left = np.ones(1, dtype=complex)
            for a in self.mps[:-1]:
                left = left @ a.sum(axis=1)
            r = np.tensordot(left, self.mps[-1], axes=(0, 0))[:, 0]
        return self.half @ r.reshape(2, 2) @ self.half.conj().T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--memory-steps", type=int, required=True)
    p.add_argument("--tol", type=float, default=1e-11)
    p.add_argument("--max-bond", type=int, default=512)
    p.add_argument("--dense", action="store_true")
    p.add_argument("--xi", type=float, default=0.8)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    start = time.perf_counter()
    eta = bath_eta(args.dt, args.memory_steps or args.steps, xi=args.xi)
    solver = QuAPI(
        args.dt,
        eta,
        args.memory_steps,
        tol=args.tol,
        max_bond=args.max_bond,
        dense=args.dense,
    )
    init = time.perf_counter() - start
    prop = 0.0
    with args.output.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["t"]
            + [
                f"rho{i}{j}_{part}"
                for i in range(2)
                for j in range(2)
                for part in ("re", "im")
            ]
            + ["sigma_z", "trace_error", "hermiticity_error"]
        )

        def row(t, r):
            writer.writerow(
                [t]
                + [v for z in r.ravel() for v in (z.real, z.imag)]
                + [
                    (r[0, 0] - r[1, 1]).real,
                    abs(np.trace(r) - 1),
                    np.linalg.norm(r - r.conj().T),
                ]
            )

        row(0, solver.rho)
        for n in range(args.steps):
            t = time.perf_counter()
            r = solver.step()
            prop += time.perf_counter() - t
            row((n + 1) * args.dt, r)
            f.flush()
    print(
        json.dumps(
            dict(
                initialization_seconds=init,
                propagation_seconds=prop,
                total_seconds=time.perf_counter() - start,
                max_bond=None if args.dense else solver.max_used_bond,
                max_relative_discard=solver.max_relative_discard,
                tolerance=None if args.dense else args.tol,
                dense=args.dense,
                xi=args.xi,
            )
        )
    )


if __name__ == "__main__":
    main()
