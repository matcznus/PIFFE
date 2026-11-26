#!/usr/bin/env python3
"""Independent i-QuAPI experiment worker; explicitly uses the dense path sum."""

import csv
import json
import resource
import sys
import time
import numpy as np
from quapi_reference import QuAPI, bath_eta

c = json.loads(sys.argv[1])
output = sys.argv[2]
memory = 0 if c["K"] == 0 else c["K"] + 1
start = time.perf_counter()
eta = bath_eta(
    c["dt"], c["steps"] if not memory else memory, xi=c["xi"], beta=c["beta"]
)
q = QuAPI(c["dt"], eta, memory, dense=True)
initialization = time.perf_counter() - start
propagation = 0.0
max_trace = 0.0
max_hermiticity = 0.0
with open(output, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["t"]
        + [
            f"rho{i}_{j}_{part}"
            for i in range(2)
            for j in range(2)
            for part in ["re", "im"]
        ]
        + ["trace_error", "hermiticity_error"]
    )
    for n in range(c["steps"] + 1):
        if n:
            start = time.perf_counter()
            rho = q.step()
            propagation += time.perf_counter() - start
        else:
            rho = q.rho
        tr = abs(np.trace(rho) - 1)
        he = np.linalg.norm(rho - rho.conj().T)
        assert np.all(np.isfinite(rho))
        max_trace = max(max_trace, tr)
        max_hermiticity = max(max_hermiticity, he)
        w.writerow(
            [n * c["dt"]] + [v for z in rho.flat for v in [z.real, z.imag]] + [tr, he]
        )
print(
    json.dumps(
        dict(
            method="i-QuAPI",
            dense=True,
            threads=1,
            initialization_seconds=initialization,
            propagation_seconds=propagation,
            total_seconds=initialization + propagation,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            max_trace_error=max_trace,
            max_hermiticity_error=max_hermiticity,
        )
    )
)
