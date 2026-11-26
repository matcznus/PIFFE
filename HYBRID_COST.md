# Cost of local QuAPI plus residual Liouville/FRODS

Updated 2026-10-10. The current manuscript recurrence is implemented in
`include/hybrid.hpp` and is the default for `--method hybrid`. The older global
and input-projected rules remain explicit comparison options. All use the
same local propagation and incoming-edge machinery. A third-order hybrid
remains unimplemented. Costs below are mathematical estimates; historical
timings do not measure the new default or establish matched-accuracy speedups.

The archived `ResidualRule::current_degrees` added for the xi=0.8 slides uses
the same ordinary and single-double-occupancy stores, hence the same
asymptotic storage bounds below. Its extra projection costs O(payload) per
step. It implements the earlier manuscript's input projection; see the final
section of `HYBRID_SCHEME.md`.
The independent SVD-compressed QuAPI benchmark is a Python reference, so its
timings must not be interpreted as an optimized C++ algorithm comparison.

## Current manuscript implementation

The default stores one complete coefficient family and no globally tracked
correction sectors. Its completed coefficient count is the manuscript's
N_coef(K_max,D_max); without a degree cutoff it is (K_max+1)3^K_max.
The first differential action allows an older degree-two pair, unlike the
archived rules. It still has at most one such pair and newest degree at most
one, so its state count has the same asymptotic dependence on K_max.
For a fixed degree cutoff, temporary D_max+1 values arise by opening the new
index from an input of degree D_max, and do not add a power of K_max.

With H completed labels and E residual edges, the same representation gives
O(M^(2*max(1,r)) H) state/buffer payload and O(H+E) graph storage. For r>=1,
propagation costs O(M^(2*r+2) H + M^(2*r) E) per step; for r=0 the current
dense pair gather costs O(M^4 H + M^2 E). These are implementation bounds,
not a change to the manuscript's matrix-operation estimates. The earlier
summation of the oldest local system pair accounts for the representation
difference, as explained in `HYBRID_SCHEME.md`.

The new default needs one local propagation, a carry, a linear differential
action, and two actions for the quadratic contribution. Its first-action
graph is larger than the older rule's, while the separate ordinary-family
store is eliminated. A small fixed-parameter benchmark at K_max=16, D_max=4,
r=0/2 and four workers measured 17.5%/5.7% longer total time and
18.1%/10.4% higher peak RSS than the global rule. The extra intermediate and
graph allocations outweighed the omitted store in these cases. See
`PERFORMANCE.md` and `results/hybrid_rule_comparison/`; these measurements do
not establish an efficiency ranking at equal numerical error.

The remaining estimates describe the shared layout and the archived global
implementation where explicitly stated.

## Definition and assumptions

Split the discretized Gaussian influence exponent as Phi=Phi_local+Phi_far.
Keep exp(-Phi_local) unexpanded for interval separations 0,...,r and use a
FRODS-like expansion for separations beyond r up to the bath-memory limit.
Here r=1 includes eta_0 and eta_1; r=2 also includes eta_2. Exact refers to
the retained discretized local influence factors, not exact continuous-time
system dynamics. Local and far diagrams must not be counted twice.

Let M be system dimension, q=M^2 the forward/backward pair dimension, and K
the number of far-history slots (up to endpoint conventions). Denote the
number of residual auxiliary history labels by H and residual transition
count by E. The following estimates assume a closed recurrence using these
labels exists and works in the eigenbasis of the single coupling operator.
The second-order ternary closure is established in `HYBRID_SCHEME.md`; these
formulas alone do not establish closure for other residual layouts.

A natural state is A_alpha(x_n,...,x_{n-r+1}), alpha=1,...,H, with each x
taking q values. For r=1 it is one M-by-M matrix per residual label; r=2
keeps two pair indices. Recent endpoints can still connect to a distant
future endpoint, so there is no automatic replacement of K by K-r.

## Storage

For r>=1, the state payload is O(q^r H)=O(M^(2r) H) complex scalars. Compared with one
ordinary M-by-M auxiliary matrix per label, the factor is M^(2(r-1)), not
M^(2r). The current density pair is already present in the local tensor.
Double precision complex payload in bytes is 16 M^(2r) H per state array.
Multiple buffers and graph storage must be added to estimate peak RAM.

The archived global implementation retains two state arrays, one shared local
transfer scratch and one first-insertion intermediate. It reuses state
storage for outputs after consuming the corresponding old state, instead of
keeping two additional output arrays and separate local scratch for each
degree. This reduces the storage constant, not its asymptotic dependence on
r, K or D. Array capacities during growth and the transient D+1 space also
contribute to the actual allocation. In the fully local limit there is one
state and one transfer buffer, with no residual intermediate.

With a shared residual graph, topology costs O(H+E), without replicating it
for every local configuration. Precomputed pair influence factors cost
O(r q^2), or a complete local transition table O(q^(r+1)). Streaming sums
avoid materializing a q^(r+1) H propagation intermediate.

For an earlier proposed branchwise residual layout, assuming
H=O(K 4^K), state storage is O(M^(2r) K 4^K). The local treatment by itself
does not reduce 4^K to 3^K, but this is not the appropriate baseline when
building the hybrid on the current ternary Liouville history representation.
For that construction, the estimate has exponential base 3,
as detailed below. For fixed residual unpaired-endpoint cap D and a fixed
local endpoint alphabet, H(K,D)=O(K^D); then payload is O(M^(2r) K^D).
These are different approximation regimes, and D-convergence is necessary.

## Archived global second-order 3^K history representation

For the current Liouville layout, an ordinary midpoint slot has three labels:
empty, one left-branch endpoint, or one right-branch endpoint. With no
unpaired-endpoint cap, K such slots give 3^K degree-zero labels. Higher
occupancies and quarter-point labels consume global correction degree;
they do not enlarge the ordinary alphabet independently at every slot.
Ignoring expiration constraints on a boundary slot, the second-order
persistent capacities are 3^K for degree zero and (K+1)3^K for degree one.
Thus their total is O(K 3^K). The analogous third-order total is
O(K^2 3^K). The second-order hybrid uses the same residual occupancy and
global degree rules. The third-order count describes the existing Dyson layout only.

The derived second-order hybrid closes on the same labels. A local QuAPI
tensor supplies q^r values per residual label for r>=1; r=0 still needs q
values for the current density pair. Local resummation retains exponential
base 3 for fixed r and M:

    state payload: O(q^r H_3(K)),
    conservative step work: O(q^(r+1) (H_3(K)+E_3(K))).

For a second-order residual layout with H_3=O(K 3^K) and E_3=O(K H_3),
these give O(M^(2r) K 3^K) payload and a conservative
O(M^(2r+2) K^2 3^K) work bound. The implementation separates the common
local transfer from diagonal residual gathers, giving
O(M^(2r+2) K 3^K + M^(2r) K^2 3^K).
These storage estimates exclude graph storage, which is O(H_3+E_3).

The implemented state is A_alpha(x_n,...,x_{n-r+1}), with alpha
the ternary residual history plus its globally bounded corrections. At a
new slice, attach the self-influence factor and the r pair factors linking
the new pair state to the stored recent pair states. Restrict residual
contractions to separations greater than r. Local factors are evaluated at
the same path indices as residual endpoint insertions, so their product
must retain mixed local/far contributions. Recent residual endpoints must
still be stored if they can connect to later distant slices.

The residual polynomial permits one insertion per cell except for one global
quadratic correction. This bounds exceptional occupancy even after local
resummation, proving ternary closure; see `HYBRID_SCHEME.md`. Local path
transfer commutes with neither arbitrary system operations nor history
summation, but its multiplication is applied at the same pair indices as
the diagonal residual insertions. The separated update therefore retains
mixed local/far diagrams without extra residual labels. The implementation
uses integrated cell coefficients consistently in both parts.

For finite memory with r>=K-1, no residual graph is needed: H=1 in degree
zero and degree one is absent. Fully local propagation has O(q^r) payload
and O(q^(r+1)) work/table size (use max(1,r) for the current pair at r=0).
Coefficient setup uses composite Simpson integration, with O(K p) bath
callback evaluations for p panels per half-cell. Coupling diagonalization
and system propagator setup are additional costs.

## Work per time step

For each old local history there are q possible new pair states. A dense
local transfer therefore costs O(q^(r+1) H), using precomputed weights (or
an additional r factor for directly multiplying r pair factors).

If every residual transition has its own local transfer, a conservative
straightforward implementation costs O(q^(r+1)(H+E)). Assuming E=O(K H)
gives O(M^(2r+2) K^2 4^K) for the earlier proposed branchwise residual layout.
This is an implementation estimate, not an optimal complexity lower bound.

If the recurrence separates a common local transfer from far-edge gathers
that act diagonally on the local pair indices, a better target is
O(q^(r+1) H + q^r E). This factorization holds for the implemented
second-order construction,
as derived in `HYBRID_SCHEME.md`. The current solver's M^3 matrix-operation
cost cannot simply be copied to a QuAPI-weighted local transfer.

For a capped residual graph with at most O(D) transitions per source, E=O(D H).
The conservative bound becomes O(M^(2r+2)(D+1) K^D); the separated target
is O(M^(2r)(M^2+D) K^D). Setup/ranking costs are additional. Total propagation
for N time steps is N times the per-step cost; parallel speedup is limited
by bandwidth and overhead and is not assumed equal to the worker count.

## Practical implications

For M=2, payload per residual label is 4,16,64 complex values for r=1,2,3,
respectively: relative to an ordinary auxiliary matrix, factors 1,4,16.
At one million residual labels a single array requires approximately
61.0,244.1,976.6 MiB, excluding buffers and topology. These are illustrative
payload calculations, not measured process memory.

The hoped-for gain is improved accuracy permitting larger h or a smaller
residual cap D. For a fixed physical memory and final time, doubling h
approximately halves K and N. If H is dominated by K^D and the hybrid
per-state overhead is a, the propagation-time ratio scales like a/2^(D+1)
with fixed r,D. For D=4 this is a/32. This is only a break-even estimate:
admissible h, cap convergence, initialization and overhead require tests.

Tests cover r=0,1,2,4, partial history tiles in general dimensions, growing
buffers, and the fully local limit through r=8. Before/after implementation
timings at identical hard-case parameters are recorded separately in
`results/hybrid_optimization/`. These do not establish a hybrid speedup at
matched accuracy over the distinct original Dyson numerical method.

## References and provenance

- Sun, Wang and Cai, JCTC 22 (2026), 8071-8093,
  DOI: https://doi.org/10.1021/acs.jctc.6c00518.
  Baseline paper FRODS: space O(M^2 K 4^K), time O(M^3 K^2 4^K).
- Standard QuAPI pair-history storage is O(M^(2K)); see the ADT discussion
  in Strathearn et al., https://arxiv.org/abs/1711.09641.
- Hybrid formulas are derived for this package's construction, not complexity
  results proved in those papers. See `HYBRID_SCHEME.md` for second-order
  closure and accuracy; higher-order hybrid extensions remain proposals.
