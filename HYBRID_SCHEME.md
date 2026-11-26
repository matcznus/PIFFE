# Second-order local QuAPI / residual Liouville scheme

This is a separate method from the existing P/Q/R solver. The construction
below defines the hybrid before any endpoint or memory truncation. It uses
one Hermitian coupling, expressed in its eigenbasis, and a centered stationary
Gaussian bath. Let h be the time step and w_a the coupling eigenvalues.

`ResidualRule::manuscript` is the default for `--method hybrid`. It implements
the current manuscript's two-stage recurrence, as detailed below. Two explicit
comparison rules retain the older implementations: `global` for the archived
Section 5 results, and `current_degrees` for the slide experiments. They retain
different Taylor terms and must not be treated as equivalent methods.

## Influence discretization

Use symmetric system/bath splitting: a half system step before the first
bath cell and after the last, and full system steps between bath cells.
For piecewise constant system paths x_j=(a_j,b_j) on full cells of width h,

    eta_0 = integral_0^h (h-u) C(u) du,
    eta_l = integral_-h^h (h-|u|) C(l*h+u) du, l >= 1,
    V_jk = (w_a[j]-w_b[j]) (eta_(j-k) w_a[k] - conj(eta_(j-k)) w_b[k]).

The influence is exp(-sum_(j>=k) V_jk). These are integrated cell
coefficients, rather than h^2 C(l*h). The finite-memory convention retains
cell separations l=0,...,K-1 when memory_steps=K; zero means full history.
The cutoff is applied to cell separation, not inside the coefficient integral.
This differs from cutting C at every point of its integration domain.

Keep exp(-V_jk) exactly when j-k <= r. r=0 resums only the self term.
For finite K, radii above K-1 are equivalent to r=K-1. During startup only
existing cells participate. Local history length is max(1,r), since the
current density pair is needed even at r=0.

## Manuscript recurrence (default)

Let Q be the result of the system propagation and the local exponential
(`generaltransfer`), and B the manuscript's differential operator
(`generaldifferentialaction`). Retain the complete family of coefficients
with at most one time step of combined degree two, all other time steps
having combined degree at most one. The update is

    H = Q + (1/2) B Q,
    A_new = Q + B H.

H only needs newest combined degree zero or one, as in
`generalhalfcoefficients`. Both stages use every admissible input coefficient;
there is no projection discarding older degree-two pairs before the quadratic
term. In particular, differentiating an older degree-two coefficient twice
contributes to the zero-index coefficient. In the implementation, three
incoming graphs evaluate BQ for the completed output, BQ for the intermediate,
and B(BQ) for the completed output. The result is Q+BQ+B(BQ)/2, with the
specified restrictions at each stage.

`x_[1]` stores the complete family; `x_[0]` is empty. Only the zero-index
coefficient contributes to the density. In the fully local case, residual
coefficients are omitted and `x_[0]` holds the local tensor instead.
The stored values use ordinary monomials: multiply by the product of the
auxiliary-index factorials to recover the manuscript's factorial coefficients.
Consequently a closing derivative has source multiplicity, while a newly
opened index has no multiplicity. This is only a basis conversion.

For finite `memory_steps=K`, the manuscript parameter is K_max=K-1. Lag K_max
is included in both stages before expiring indices are set to zero. The
intermediate allows total degree D_max+1; completed coefficients use D_max.
`max_degree` (CLI `--max-degree`) sets literal D_max, including zero. If absent,
`max_open` keeps its existing convention: zero means no degree cutoff.

The local tensor stores max(1,r) system pairs. For r>=1 it sums the oldest
pair immediately after its last local influence factor is used. The paper
keeps this pair until the next propagation. All remaining operations depend
on the newest pair and auxiliary indices, so these sums commute with the
residual update; both representations give the same coefficients after
summing that oldest system pair, and the same density.

For Section 2's FRODS variant, set `exact_self=false` and r=0. Q then omits
the self exponential; the output is `(I-V_nn) Q + BQ + B(BQ)/2`. The linear
self term is additive and is not included in the intermediate.

`tests/test_manuscript.cpp` independently differentiates factorial polynomials
on complete system paths, then compares every stored coefficient and the
density. It covers both stages, finite/full memory, startup, expiration,
degree caps including zero, and the additive self term. The two-step
constant-correlation example explicitly distinguishes all three rules.
The oscillator and parallel tests in `tests/test_hybrid.cpp` use this default;
the global path/Wick reference there explicitly selects `global`.

## Archived global residual polynomial and closure

At fixed system path introduce formal centered Gaussian variables z_j with
symmetric covariance E[z_j z_k]=-V_jk for j>k with j-k>r and j-k<K
(if K is finite); all other covariances, including the diagonal, vanish.
This is a Wick functional, not a positive Gaussian probability distribution.
The exact residual influence equals E[exp(sum_j z_j)]. Replace it by

    E[ product_j (1+z_j)
       + (1/2) sum_k z_k^2 product_(j!=k) (1+z_j) ].

Thus each cell has at most one residual insertion, except for at most one
cell with two insertions. The correction degree is global; it never resets
when vertices close or memory shifts. Local exponential factors multiply
this entire polynomial at the same system path, including every retained
mixed local/residual contribution. No local contraction occurs in the
residual Wick functional.

A chronological Wick recurrence stores uncontracted left/right endpoints.
An insertion at current pair x=(a,b) either opens an endpoint with weight
-i*h*w_a (left) or +i*h*w_b (right), or closes an old endpoint of multiplicity
m with weight

    -i*(w_a-w_b)*m*eta_l/h           (old left),
    -i*(w_a-w_b)*m*conj(eta_l)/h     (old right).

Only l>r is allowed for closing. These weights reproduce -V_jk after summing
the two old endpoint branches. Let B denote this insertion operator, T the
local path transfer including the new local influence factors, and S the
residual history shift. Each step, from old states only, is

    A0_new = S T A0 + B S T A0,
    A1_new = S T A1 + B S T A1 + (1/2) B B S T A0.

In implementation the first insertion and shift are fused; the intermediate
between the two B operations is not a completed state. Apply an endpoint cap
D only at completed words, permitting D+1 in that intermediate, as in the
existing solver. Persistent states discard any endpoint that has exhausted
its last possible contraction opportunity, never sum it into the density.

The ordinary slot alphabet is {empty,left,right}. Double occupancy costs one
correction degree, so there is at most one such slot, even after contractions.
This proves closure with O(K 3^K) residual labels at second order before a
vertex cap. Local history multiplies payload by M^(2*max(1,r)); for r>=1 this
is the earlier M^(2r) estimate. The local transfer is independent of residual
labels, and insertions are diagonal in its current pair: separated transfer
and edge gathers retain all mixed terms. No new alphabet is needed at each
old residual slot.

## Global-rule accuracy and common limits

For bounded coupling and bounded smooth C on a fixed time interval, each
pair weight is O(h^2), and the sum of absolute pair weights incident on a
fixed cell is O(h). In the absolute diagram expansion, the first omitted
patterns are a cell with at least three residual endpoints or two different
cells with at least two each. Their summed weights are bounded by
O(N*h^3)+O(N^2*h^4)=O(h^2), times a bounded exponential diagram sum.
The retained polynomial therefore has global second-order residual error.
Together with symmetric splitting and sufficiently accurate eta integration,
the uncapped, full-memory method is second order. This is an asymptotic
argument, not a claim of stability at every h or uniform accuracy at strong
coupling. Vertex and finite-memory errors require separate convergence tests.
Fixed r and fixed physical local range are both covered by the absolute
bounds. Smoothness and quadrature resolution must be checked for the bath.

When r>=K-1 for finite K, there are no residual covariances: omit residual
auxiliaries entirely and recover finite-memory QuAPI. For full history the
same density limit holds while the number of elapsed cells is <=r+1, but
residual endpoints must still be retained for their possible future use.
With zero coupling, the system evolution is exact. No normalization,
positivity projection, or amplitude pruning is part of this method.

## Implementation and verification

Implementation details and recorded tests are documented in README.md and
HYBRID_COST.md. The polynomial identity above supplies an independent
small-path Wick reference; an exact system-plus-oscillator calculation
supplies a separate continuous-time convergence reference.

## Archived input-projected rule for the slides

An earlier manuscript revision tested the current auxiliary indices before
allowing a quadratic insertion. It is retained explicitly through
`HybridSettings::ResidualRule::current_degrees` (CLI `--residual-rule
current-degrees`) to reproduce the slide results. With R projecting onto
indices having at most one endpoint in each old cell, the recurrence is

    A_new = (I+B) S T A + (1/2) B B S T R A.

R acts on the input before both B actions. As in the global scheme, at most
one cell in a persistent auxiliary index has double occupancy, and the
intermediate can contain D+1 endpoints. After contraction removes a double
occupancy, a later quadratic insertion may be admitted. Consequently this
is not the global single-quadratic polynomial derived above. It also differs
from the current manuscript recurrence, which has no R projection.

The implementation keeps the complete family in `x_[1]` and its R projection
in `x_[0]`, refreshing that projection only after completing the step. Only
the constant coefficient of the complete family contributes to the density;
the two arrays must not be summed as correction degrees in this mode.

Method 2 uses radius zero, with the self exponential in T. Method 3 uses
positive radius, with all retained local factors in T. Method 1 instead sets
`exact_self=false` (allowed only with radius zero and this degree rule). Its
transfer omits the self exponential and the update is

    A_new = (I - V_nn) S T A + B S T A + (1/2) B B S T R A.

In particular, the linear self term is additive; it does not multiply the
linear or quadratic B terms. This was the input-projected interpretation of the
manuscript's equation `A-Q-second-order-expanded`. Each mode uses the same
symmetric system half-steps and integrated coefficients.

`tests/test_local_quapi.cpp` independently enumerates complete system paths
and chronological multigraph weights for these variants, checks finite/full
memory and caps, compares auxiliary arrays bitwise across worker counts, and
tests second-order convergence against an oscillator matrix exponential.
The separate Python QuAPI reference uses an augmented density tensor,
optionally SVD compressed; it shares no auxiliary recurrence code.
