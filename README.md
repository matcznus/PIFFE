# PIFFE

C++17/OpenMP implementation of the path integral method with far-field expansion
(PIFFE) for open quantum dynamics, accompanying **A Path Integral Method with
Far-Field Expansion for Open Quantum Dynamics** by Zhenning Cai.

PIFFE provides a second-order deterministic scheme with no stochastic or
tensor-compression errors. It retains nearby bath influence terms in exponential
form and expands the far-field contribution. Memory length and total auxiliary
degree provide independent controls over cost and truncation error.

Contact: [Zhenning Cai](mailto:matcz@nus.edu.sg), Department of Mathematics,
National University of Singapore.

## Build

Requirements: a C++17 compiler, GNU Make, and OpenMP. Python 3.10 or newer with
NumPy, SciPy and Matplotlib is needed for Python checks and analysis. The
experiment wrappers use Linux `/usr/bin/time` and `prlimit` to record memory
and enforce allocation limits. No GPU or proprietary numerical library is needed.

```sh
python3 -m pip install -r requirements.txt
make -j4
make check
```

One Makefile builds the `dyson` command-line program and three experiment drivers
in `bin/`. `make check` runs the C++ tests, CLI regressions, independent QuAPI
checks, and measurement-wrapper tests. `make clean` removes built executables.
An optional `make sanitize` target requires the compiler's AddressSanitizer and
UndefinedBehaviorSanitizer runtimes.

For a serial build, run `make clean` followed by `make USE_OPENMP=0`; use one
worker. The full parallel regression suite requires OpenMP. Override `CXX`,
`CXXFLAGS` or `PYTHON` through Make variables as needed. Optional BLAS support
uses `USE_BLAS=1 BLAS_LIBS=-lopenblas`; keep `OPENBLAS_NUM_THREADS=1` when
parallelizing over auxiliary states.

## Small example

```sh
make example
```

This runs PIFFE, FRODS and independent QuAPI for the small spin–boson example in
[`examples/spin.json`](examples/spin.json). It writes full density trajectories,
parameters, source hashes, timings and peak RSS under `output/example/`.
This is a runnable demonstration, not a claim of convergence at these cutoffs.
The runner preserves existing results and rejects stale or failed cached runs;
use a fresh output folder when changing settings.

To run the solver directly:

```sh
./dyson --method hybrid --residual-rule manuscript --order 2 \
  --local-radius 1 --dt .1 --steps 10 --memory-steps 5 \
  --max-degree 3 --xi .1 --beta 5 --omega-c 2.5 --omega-max 10 \
  --threads 1 --output example.csv
```

The CLI's default method is the separate original Dyson solver, so explicitly
select `--method hybrid` for PIFFE. `./dyson --help` lists all options.

## Code organization

| Location | Purpose |
|---|---|
| `include/hybrid.hpp` | PIFFE recurrence, local influence factors, auxiliary graph, deterministic propagation |
| `include/dyson_core.hpp` | Dense matrices, system models and Ohmic bath |
| `include/detail/ranked_space.hpp` | Combinatorial indexing of auxiliary states |
| `include/dyson.hpp` | Separate original Liouville P/Q/R schemes of orders two and three |
| `src/main.cpp` | CLI and trajectory output |
| `benchmarks/` | Experiment drivers, runners and independent QuAPI reference |
| `tests/` | Independent path/polynomial and oscillator checks, concurrency and CLI regressions |
| `manuscript/` | Figure-generation source |
| `scripts/` | Archive-based trajectory replay, plotting and provenance helpers |

The header-only API accepts finite Hermitian Hamiltonians and couplings. The
experiment drivers explicitly select the manuscript recurrence. The FRODS
comparison uses its additive self-influence variant, rather than substituting
the separate P/Q/R solver. See [`HYBRID_SCHEME.md`](HYBRID_SCHEME.md) for the
recurrence and representation, and [`HYBRID_COST.md`](HYBRID_COST.md) for costs.
Historical alternatives in those documents are labelled explicitly.

## Numerical conventions

- JSON configuration field `K` means the paper's K_max. The CLI/API instead
  uses `memory_steps = K_max + 1`; zero means full history.
- `max_degree` means literal D_max, including zero. The older `max_open=0`
  convention means unlimited degree.
- Temporary coefficients can reach D_max+1 before truncation of the completed
  step. The largest retained lag contributes before old indices expire.
- Incoming edges are sorted so summation order is deterministic across OpenMP
  worker counts. No normalization, positivity repair or amplitude pruning is used.
- Time-step, memory-length and degree-cutoff errors need separate checks.
  Array-allocation limits do not bound total process RAM.

CSV indices are zero based. Raw densities are written as separate real and
imaginary components. Resource records distinguish initialization, propagation,
solver total, process wall time and peak RSS; observed timings depend on the host.

## Paper data and figures

This repository initially contains source code and a small example configuration.
The complete code-and-data package has been prepared separately; a public download
link will be added when that package is released.

`make figures`, `make smoke`, and `scripts/replay.py` require the complete package's
raw data, original-source provenance, and paper snapshot. Until the data release
is available, use `make check` and `make example`, which work from this repository
alone. The complete package includes a figure/table map and archived measurements;
the long 50-level simulations are not launched by the standard checks.
