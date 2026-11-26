#pragma once
#include "dyson_core.hpp"
#include "detail/ranked_space.hpp"
#include <chrono>
#include <exception>
#include <optional>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace dyson {
struct HybridSettings : SolverSettings {
    // The manuscript uses the complete coefficient family in both stages.
    // The other rules reproduce the older global and input-projected sums.
    enum class ResidualRule { global, current_degrees, manuscript };
    ResidualRule residual_rule = ResidualRule::manuscript;
    // Literal manuscript D_max, including zero. If absent, use max_open's
    // existing convention (zero means no degree cutoff).
    std::optional<std::size_t> max_degree;
    bool exact_self = true; // false: Method 1's additive -V_nn Q (radius zero only).
    std::size_t local_radius = 1;
    std::size_t max_values = 16000000; // Complex scalars per array, not total RAM.
    unsigned influence_panels = 32;    // Even Simpson panels on each smooth half.
    bool prebuild_window = true;
};

// See HYBRID_SCHEME.md for the discretization, Wick closure and degree rule.
// PIFFE uses a local system-pair tensor for each residual auxiliary label.
// The manuscript rule stores the complete family in x_[1]; x_[0] is used
// only by the fully local limit or explicitly selected historical rules.
class HybridSolver {
    using Index = detail::Index;
    using Space = detail::Space;
    using Key = detail::PackedKey;
    using Kind = detail::Kind;
    static constexpr Index none = detail::none;
    struct Edge {
        Index source;
        unsigned kind;
        Complex coefficient;
    };
    struct Graph {
        std::vector<std::size_t> offsets;
        std::vector<Edge> edges;
    };
    struct LocalEdge {
        std::size_t source;
        Complex weight;
    };
    struct Plan {
        std::vector<Index> carry[2], first_to_zero, ordinary_from_full;
        Graph first, one, second;
        std::size_t source_slots = 0, target_slots = 0;
    };
    HybridSettings settings_;
    std::function<Complex(double)> correlation_;
    std::size_t dimension_, pairs_, radius_, steps_ = 0, slots_ = 0, history_ = 0;
    std::size_t histories_ = 0, target_histories_ = 0, fanout_ = 0, local_step_ = 0;
    int threads_ = 1;
    bool residual_ = true, ready_ = false;
    Matrix initial_, finish_, finish_adjoint_, unitary_;
    std::vector<double> eigenvalues_;
    std::vector<Complex> eta_, transfer_, x_[2], local_, temporary_;
    std::vector<LocalEdge> local_edges_;
    Space spaces_[2];
    Plan plan_;
    std::size_t nonzero_[2] = {1, 0};
    double initialization_seconds_ = 0;
    using Clock = std::chrono::steady_clock;

    std::size_t degree_cap() const {
        return settings_.max_degree.value_or(settings_.max_open);
    }
    bool bounded_degree() const {
        return settings_.max_degree.has_value() || settings_.max_open;
    }

    static bool finite_complex(Complex z) {
        return std::isfinite(z.real()) && std::isfinite(z.imag());
    }
    static std::size_t product(std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::length_error("Hybrid size overflow");
        return a * b;
    }
    void check_values(std::size_t n) const {
        if (n > settings_.max_values)
            throw std::runtime_error("Hybrid max-values exceeded (per array)");
    }
    void resize(std::vector<Complex> &a, std::size_t rows, std::size_t columns) const {
        const auto n = product(rows, columns);
        check_values(n);
        a.resize(n);
    }
    std::size_t power(std::size_t exponent) const {
        std::size_t v = 1;
        for (std::size_t j = 0; j < exponent; ++j) {
            v = product(v, pairs_);
            check_values(v);
        }
        return v;
    }
    template <class F> void chunks(std::size_t n, F work) const {
        std::exception_ptr error;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) if (threads_ > 1 && n > 256)
#endif
        for (std::size_t begin = 0; begin < n; begin += 256) {
            try {
                work(begin, std::min(n, begin + 256));
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(dyson_hybrid_exception)
#endif
                {
                    if (!error)
                        error = std::current_exception();
                }
            }
        }
        if (error)
            std::rethrow_exception(error);
    }
    // Cyclic complex Hermitian Jacobi diagonalization; columns of v are eigenvectors.
    static Matrix diagonalize(Matrix a, std::vector<double> &eigenvalues) {
        Matrix v = Matrix::identity(a.n);
        const double tolerance = 4e-15 * std::max(1.0, a.norm());
        bool converged = false;
        for (unsigned sweep = 0; sweep < 100; ++sweep) {
            double largest = 0;
            for (std::size_t p = 0; p < a.n; ++p)
                for (std::size_t q = p + 1; q < a.n; ++q) {
                    const double magnitude = std::abs(a(p, q));
                    largest = std::max(largest, magnitude);
                    if (magnitude <= tolerance)
                        continue;
                    const Complex phase = a(p, q) / magnitude;
                    const double tau = (a(q, q).real() - a(p, p).real()) / (2 * magnitude);
                    const double t =
                        std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                    const double c = 1 / std::sqrt(1 + t * t), s = t * c;
                    for (std::size_t k = 0; k < a.n; ++k) {
                        if (k != p && k != q) {
                            const auto ap = a(k, p), aq = a(k, q);
                            a(k, p) = c * ap - s * std::conj(phase) * aq;
                            a(k, q) = s * phase * ap + c * aq;
                            a(p, k) = std::conj(a(k, p));
                            a(q, k) = std::conj(a(k, q));
                        }
                        const auto vp = v(k, p), vq = v(k, q);
                        v(k, p) = c * vp - s * std::conj(phase) * vq;
                        v(k, q) = s * phase * vp + c * vq;
                    }
                    a(p, p) = a(p, p).real() - t * magnitude;
                    a(q, q) = a(q, q).real() + t * magnitude;
                    a(p, q) = a(q, p) = 0;
                }
            if (largest <= tolerance) {
                converged = true;
                break;
            }
        }
        if (!converged)
            throw std::runtime_error("Coupling eigensystem did not converge");
        eigenvalues.resize(a.n);
        for (std::size_t j = 0; j < a.n; ++j)
            eigenvalues[j] = a(j, j).real();
        return v;
    }
    Complex correlation(double t) const {
        const auto c = correlation_(t);
        if (!finite_complex(c))
            throw std::runtime_error("Nonfinite hybrid bath correlation");
        return c;
    }
    // Integrate the triangular cell weights using Simpson quadrature.
    // The memory cutoff selects whole cell separations, not integration points.
    void coefficients(std::size_t count) {
        const double h = settings_.dt;
        while (eta_.size() < count) {
            const auto lag = eta_.size();
            Complex value = 0;
            const auto panels = settings_.influence_panels;
            for (unsigned j = 0; j <= panels; ++j) {
                const double u = h * (double(j) / panels);
                const double weight = (j == 0 || j == panels) ? 1 : (j % 2 ? 4 : 2);
                const Complex integrand =
                    lag == 0 ? correlation(u) : correlation(lag * h + u) + correlation(lag * h - u);
                value += weight * (h - u) * integrand;
            }
            value *= h / (3 * double(panels));
            if (!finite_complex(value))
                throw std::runtime_error("Nonfinite integrated influence");
            eta_.push_back(value);
        }
    }
    Complex influence(std::size_t lag, std::size_t newer, std::size_t older) const {
        const double difference =
            eigenvalues_[newer / dimension_] - eigenvalues_[newer % dimension_];
        return difference * (eta_[lag] * eigenvalues_[older / dimension_] -
                             std::conj(eta_[lag]) * eigenvalues_[older % dimension_]);
    }
    // Append the newest forward/backward system pair and sum the oldest
    // pair after its final local influence factor. Reuse the saturated map.
    void build_local() {
        const auto n = steps_ + 1;
        const auto length = std::min(n, std::max(std::size_t(1), radius_));
        if (local_step_ >= 2 && history_ == length && local_step_ > radius_ && steps_ > radius_)
            return;
        target_histories_ = power(length);
        fanout_ = steps_ == 0 || length > history_ ? 1 : pairs_;
        const auto count = product(target_histories_, fanout_);
        check_values(count);
        local_edges_.resize(count);
        const auto stride = steps_ ? power(history_ - 1) : 1;
        chunks(target_histories_, [&](std::size_t a, std::size_t b) {
            for (auto dest = a; dest < b; ++dest) {
                const auto current = dest % pairs_, prefix = dest / pairs_;
                for (std::size_t d = 0; d < fanout_; ++d) {
                    const auto old = steps_ == 0 ? current : prefix + d * stride;
                    Complex exponent =
                        settings_.exact_self ? influence(0, current, current) : Complex(0);
                    auto key = old;
                    for (std::size_t lag = 1; lag <= std::min(radius_, steps_); ++lag) {
                        exponent += influence(lag, current, key % pairs_);
                        key /= pairs_;
                    }
                    const auto weight =
                        std::exp(-exponent) *
                        (steps_ ? transfer_[current * pairs_ + old % pairs_] : Complex(1));
                    if (!finite_complex(weight))
                        throw std::runtime_error("Nonfinite local influence weight");
                    local_edges_[dest * fanout_ + d] = {old, weight};
                }
            }
        });
        local_step_ = n;
    }
    Space persistent(std::size_t n, unsigned degree) const {
        return Space(n, degree, degree_cap(), settings_.memory_steps && n == settings_.memory_steps,
                     Kind::persistent, settings_.max_states, settings_.max_degree.has_value());
    }
    void key(const Space &source, std::size_t row, bool shift, Key &k) const {
        source.key(row, k);
        if (shift) {
            if (settings_.memory_steps && source.slots == settings_.memory_steps)
                k.erase(k.begin());
            k.push_back(0);
        }
    }
    template <class Emit>
    void transitions(Key &k, const Space &dest, std::size_t cap, Emit emit) const {
        std::size_t count = 0;
        for (auto code : k)
            count += ((code >> 4) & 3) + ((code >> 6) & 3);
        const auto last = k.back();
        if (!cap || count < cap)
            for (unsigned branch = 0; branch < 2; ++branch) {
                k.back() = static_cast<std::uint16_t>(last + (branch ? 64 : 16));
                const auto target = dest.find(k);
                if (target != none)
                    emit(target, branch, Complex(1));
            }
        k.back() = last;
        for (std::size_t j = 0; j < k.size(); ++j) {
            const auto lag = k.size() - 1 - j;
            if (lag <= radius_)
                continue;
            const auto code = k[j];
            for (unsigned branch = 0; branch < 2; ++branch) {
                const auto mult = branch ? ((code >> 6) & 3) : ((code >> 4) & 3);
                if (!mult)
                    continue;
                k[j] = static_cast<std::uint16_t>(code - (branch ? 64 : 16));
                const auto target = dest.find(k);
                if (target != none)
                    emit(target, 2, double(mult) * (branch ? std::conj(eta_[lag]) : eta_[lag]));
            }
            k[j] = code;
        }
    }
    std::vector<Index> mapping(const Space &source, const Space &dest, bool shift) const {
        std::vector<Index> result(source.count, none);
        chunks(source.count, [&](std::size_t a, std::size_t b) {
            Key k;
            for (auto row = a; row < b; ++row) {
                key(source, row, shift, k);
                result[row] = dest.find(k);
            }
        });
        return result;
    }
    // Incoming CSR edges are sorted by source after parallel construction.
    // This fixes floating-point accumulation order across thread counts.
    Graph graph(const Space &source, const Space &dest, std::size_t cap, bool shift) const {
        Graph g;
        g.offsets.assign(dest.count + 1, 0);
        chunks(source.count, [&](std::size_t a, std::size_t b) {
            Key k;
            for (auto row = a; row < b; ++row) {
                key(source, row, shift, k);
                transitions(k, dest, cap, [&](Index target, unsigned, Complex) {
#ifdef _OPENMP
#pragma omp atomic update
#endif
                    ++g.offsets[target];
                });
            }
        });
        std::size_t total = 0;
        for (auto &offset : g.offsets) {
            const auto count = offset;
            offset = total;
            if (count > std::numeric_limits<std::size_t>::max() - total)
                throw std::length_error("Hybrid graph overflow");
            total += count;
        }
        g.edges.resize(total);
        auto cursor = g.offsets;
        chunks(source.count, [&](std::size_t a, std::size_t b) {
            Key k;
            for (auto row = a; row < b; ++row) {
                key(source, row, shift, k);
                transitions(k, dest, cap, [&](Index target, unsigned kind, Complex coefficient) {
                    std::size_t at;
#ifdef _OPENMP
#pragma omp atomic capture
#endif
                    {
                        at = cursor[target];
                        ++cursor[target];
                    }
                    g.edges[at] = {static_cast<Index>(row), kind, coefficient};
                });
            }
        });
        chunks(dest.count, [&](std::size_t a, std::size_t b) {
            for (auto row = a; row < b; ++row)
                std::sort(g.edges.begin() + g.offsets[row], g.edges.begin() + g.offsets[row + 1],
                          [](const Edge &x, const Edge &y) {
                              if (x.source != y.source)
                                  return x.source < y.source;
                              if (x.kind != y.kind)
                                  return x.kind < y.kind;
                              if (x.coefficient.real() != y.coefficient.real())
                                  return x.coefficient.real() < y.coefficient.real();
                              return x.coefficient.imag() < y.coefficient.imag();
                          });
        });
        return g;
    }
    // Build/reuse the coefficient maps. Keep the temporary D_max+1 family:
    // its extra endpoint can close during the second differential action.
    void prepare() {
        const auto start = Clock::now();
        const auto next_slots =
            settings_.memory_steps ? std::min(settings_.memory_steps, slots_ + 1) : slots_ + 1;
        const auto needed = residual_ ? next_slots : std::min(steps_ + 1, radius_ + 1);
        coefficients(needed);
        build_local();
        if (residual_ &&
            (!ready_ || plan_.source_slots != slots_ || plan_.target_slots != next_slots)) {
            const bool manuscript =
                settings_.residual_rule == HybridSettings::ResidualRule::manuscript;
            Space next[2];
            if (manuscript)
                next[0].count = 0;
            else
                next[0] = persistent(next_slots, 0);
            next[1] = persistent(next_slots, 1);
            // BQ has newest degree at most one. Older indices may include
            // one degree-two pair, and the total may temporarily reach D+1.
            Space temp(next_slots, 0, degree_cap(), false,
                       manuscript ? Kind::first_one : Kind::first_zero, settings_.max_states,
                       settings_.max_degree.has_value());
            Plan plan;
            plan.source_slots = slots_;
            plan.target_slots = next_slots;
            for (unsigned q = 0; q < 2; ++q)
                plan.carry[q] = mapping(spaces_[q], next[q], true);
            const auto cap = degree_cap();
            plan.first =
                graph(spaces_[manuscript ? 1 : 0], temp, bounded_degree() ? cap + 1 : 0, true);
            if (!manuscript)
                plan.first_to_zero = mapping(temp, next[0], false);
            plan.one = graph(spaces_[1], next[1], cap, true);
            plan.second = graph(temp, next[1], cap, false);
            if (settings_.residual_rule == HybridSettings::ResidualRule::current_degrees)
                plan.ordinary_from_full = mapping(next[0], next[1], false);
            spaces_[0] = std::move(next[0]);
            spaces_[1] = std::move(next[1]);
            plan_ = std::move(plan);
            ready_ = true;
        }
        // Both degrees use the same transfer scratch, sequentially. Keep its
        // size fixed at the larger source so repeated shrink/grow does not
        // value-initialize the buffer on every step.
        const auto source_rows = std::max(x_[0].size(), x_[1].size()) / histories_;
        resize(local_, source_rows, target_histories_);
        if (residual_) {
            resize(temporary_, plan_.first.offsets.size() - 1, target_histories_);
            for (unsigned q = 0; q < 2; ++q) {
                const auto count = product(spaces_[q].count, target_histories_);
                check_values(count);
                // Reserve without changing the old source shape or values.
                if (x_[q].capacity() < count)
                    x_[q].reserve(count);
            }
        }
        initialization_seconds_ += std::chrono::duration<double>(Clock::now() - start).count();
    }
    template <std::size_t Fanout> void local_transfer_impl(unsigned degree) {
        const auto &source = x_[degree];
        const auto count = product(source.size() / histories_, target_histories_);
        chunks(count, [&](std::size_t a, std::size_t b) {
            for (auto i = a; i < b; ++i) {
                const auto row = i / target_histories_, history = i % target_histories_;
                Complex value = 0;
                const auto *edges = local_edges_.data() + history * fanout_;
                const auto *values = source.data() + row * histories_;
                for (std::size_t j = 0; j < (Fanout ? Fanout : fanout_); ++j)
                    value += edges[j].weight * values[edges[j].source];
                local_[i] = value;
            }
        });
    }
    void local_transfer(unsigned degree) {
        // Fixed fanout lets the compiler unroll the common two-level kernel;
        // startup and general system dimensions retain the same sum order.
        if (fanout_ == 4)
            local_transfer_impl<4>(degree);
        else if (fanout_ == 1)
            local_transfer_impl<1>(degree);
        else
            local_transfer_impl<0>(degree);
    }
    void clear(std::vector<Complex> &values) const {
        chunks(values.size(), [&](std::size_t a, std::size_t b) {
            std::fill(values.begin() + a, values.begin() + b, Complex(0));
        });
    }
    void pass(const std::vector<Complex> &source, const std::vector<Index> &map,
              std::vector<Complex> &dest, bool linear_self = false) const {
        chunks(map.size(), [&](std::size_t a, std::size_t b) {
            for (auto row = a; row < b; ++row)
                if (map[row] != none)
                    for (std::size_t j = 0; j < target_histories_; ++j) {
                        if (linear_self)
                            dest[map[row] * target_histories_ + j] +=
                                (Complex(1) - influence(0, j % pairs_, j % pairs_)) *
                                source[row * target_histories_ + j];
                        else
                            dest[map[row] * target_histories_ + j] +=
                                source[row * target_histories_ + j];
                    }
        });
    }
    template <bool Add>
    void apply(const std::vector<Complex> &source, const Graph &g, std::vector<Complex> &dest,
               double scale = 1) const {
        // One graph walk serves a tile of contiguous local histories. Each
        // component still accumulates sorted edges in the original order.
        constexpr std::size_t tile = 16;
        const auto tiles = target_histories_ / tile + (target_histories_ % tile != 0);
        const auto jobs = product(g.offsets.size() - 1, tiles);
        chunks(jobs, [&](std::size_t a, std::size_t b) {
            for (auto job = a; job < b; ++job) {
                const auto row = job / tiles, hist = (job % tiles) * tile;
                const auto count = std::min(tile, target_histories_ - hist);
                Complex left[tile]{}, right[tile]{}, closed[tile]{};
                for (auto j = g.offsets[row]; j < g.offsets[row + 1]; ++j) {
                    const auto &edge = g.edges[j];
                    const auto *values = source.data() + edge.source * target_histories_ + hist;
                    if (edge.kind == 0)
                        for (std::size_t k = 0; k < count; ++k)
                            left[k] += values[k];
                    else if (edge.kind == 1)
                        for (std::size_t k = 0; k < count; ++k)
                            right[k] += values[k];
                    else
                        for (std::size_t k = 0; k < count; ++k)
                            closed[k] += edge.coefficient * values[k];
                }
                for (std::size_t k = 0; k < count; ++k) {
                    const auto pair = (hist + k) % pairs_;
                    const auto wa = eigenvalues_[pair / dimension_],
                               wb = eigenvalues_[pair % dimension_];
                    const auto value =
                        (-I * scale) * (settings_.dt * (wa * left[k] - wb * right[k]) +
                                        (wa - wb) * closed[k] / settings_.dt);
                    auto &output = dest[row * target_histories_ + hist + k];
                    if constexpr (Add)
                        output += value;
                    else
                        output = Complex(0) + value; // same arithmetic as cleared +=
                }
            }
        });
    }

  public:
    HybridSolver(Matrix hs, Matrix ws, Matrix initial, std::function<Complex(double)> correlation,
                 HybridSettings settings = {}, int threads = 1)
        : settings_(settings), correlation_(std::move(correlation)), dimension_(hs.n),
          pairs_(product(hs.n, hs.n)), radius_(settings.local_radius),
          initial_(std::move(initial)) {
        if (!dimension_ || ws.n != dimension_ || initial_.n != dimension_ || !(settings.dt > 0) ||
            !std::isfinite(settings.dt) || !settings.max_states || settings.max_states >= none ||
            !settings.max_values || threads < 0 ||
            settings.max_open >= std::numeric_limits<std::size_t>::max() - 1 ||
            degree_cap() >= std::numeric_limits<std::size_t>::max() - 1 ||
            settings.influence_panels < 2 || settings.influence_panels % 2 ||
            radius_ == std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("Invalid hybrid settings");
        for (const auto *a : {&hs, &ws, &initial_})
            if (a->data.size() != pairs_ || !finite(*a) ||
                (a->adjoint() - *a).norm() > 1e-11 * std::max(1.0, a->norm()))
                throw std::invalid_argument("Hybrid matrices must be finite and Hermitian");
        if (std::abs(initial_.trace() - Complex(1)) > 1e-11)
            throw std::invalid_argument("Initial density must have unit trace");
#ifdef _OPENMP
        threads_ = threads ? threads : omp_get_max_threads();
#else
        if (threads > 1)
            throw std::invalid_argument("Rebuild with OpenMP to use multiple threads");
#endif
        if (settings.memory_steps)
            radius_ = std::min(radius_, settings.memory_steps - 1);
        if (!settings.exact_self &&
            (settings.local_radius != 0 ||
             settings.residual_rule == HybridSettings::ResidualRule::global))
            throw std::invalid_argument(
                "Linear self influence requires radius zero and a nonglobal residual rule");
        residual_ = !(settings.memory_steps && radius_ == settings.memory_steps - 1);
        if (!settings.exact_self)
            residual_ = true;
        if (!residual_)
            spaces_[1].count = 0;
        if (residual_ && settings.residual_rule == HybridSettings::ResidualRule::manuscript) {
            spaces_[0].count = 0;
            nonzero_[0] = 0;
            nonzero_[1] = 1;
        } else if (residual_ &&
                   settings.residual_rule == HybridSettings::ResidualRule::current_degrees)
            nonzero_[1] = 1;
        check_values(pairs_);
        check_values(product(pairs_, pairs_));
        const auto basis = diagonalize(ws, eigenvalues_), adjoint = basis.adjoint();
        hs = adjoint * hs * basis;
        const auto half = expm((-I * settings.dt / 2.0) * hs);
        unitary_ = half * half;
        finish_ = basis * half;
        finish_adjoint_ = finish_.adjoint();
        const auto start = half * (adjoint * initial_ * basis) * half.adjoint();
        transfer_.resize(product(pairs_, pairs_));
        for (std::size_t y = 0; y < pairs_; ++y)
            for (std::size_t x = 0; x < pairs_; ++x)
                transfer_[y * pairs_ + x] = unitary_(y / dimension_, x / dimension_) *
                                            std::conj(unitary_(y % dimension_, x % dimension_));
        histories_ = pairs_;
        if (residual_ && settings.prebuild_window && settings.memory_steps) {
            const auto started = Clock::now();
            slots_ = settings.memory_steps;
            for (unsigned q = 0; q < 2; ++q)
                if (spaces_[q].count)
                    spaces_[q] = persistent(slots_, q);
            initialization_seconds_ +=
                std::chrono::duration<double>(Clock::now() - started).count();
        }
        for (unsigned q = 0; q < 2; ++q)
            resize(x_[q], spaces_[q].count, histories_);
        if (!x_[0].empty())
            std::copy(start.data.begin(), start.data.end(), x_[0].begin());
        if (residual_ && settings_.residual_rule != HybridSettings::ResidualRule::global)
            std::copy(start.data.begin(), start.data.end(), x_[1].begin());
    }
    // All right-hand-side contributions use the previous coefficient family.
    // Expiring indices contribute at the last retained lag before removal.
    void step() {
        if (steps_ == std::numeric_limits<std::size_t>::max() ||
            !std::isfinite((steps_ + 1) * settings_.dt))
            throw std::length_error("Hybrid time overflow");
        prepare();
        if (residual_ && settings_.residual_rule == HybridSettings::ResidualRule::manuscript) {
            // Q + B(Q + BQ/2), with all admissible inputs in Q. The ordinary
            // monomial basis moves factorials into closing multiplicities.
            local_transfer(1);
            apply<false>(local_, plan_.first, temporary_);
            resize(x_[1], spaces_[1].count, target_histories_);
            clear(x_[1]);
            pass(local_, plan_.carry[1], x_[1], !settings_.exact_self);
            apply<true>(local_, plan_.one, x_[1]);
            apply<true>(temporary_, plan_.second, x_[1], 0.5);
            slots_ = plan_.target_slots;
        } else if (residual_) {
            const bool conditional =
                settings_.residual_rule == HybridSettings::ResidualRule::current_degrees;
            // Degree zero only needs its old state until its local transfer.
            // Preserve B S T A0 in temporary_ for the global quadratic term.
            local_transfer(0);
            apply<false>(local_, plan_.first, temporary_);
            resize(x_[0], spaces_[0].count, target_histories_);
            if (!conditional) {
                clear(x_[0]);
                pass(local_, plan_.carry[0], x_[0]);
                pass(temporary_, plan_.first_to_zero, x_[0]);
            }
            // Degree one's old state is still untouched. Reuse local_ now.
            local_transfer(1);
            resize(x_[1], spaces_[1].count, target_histories_);
            clear(x_[1]);
            pass(local_, plan_.carry[1], x_[1], !settings_.exact_self);
            apply<true>(local_, plan_.one, x_[1]);
            apply<true>(temporary_, plan_.second, x_[1], 0.5);
            if (conditional) {
                // This is R applied to the complete new family, not a global
                // correction-degree reset. It is tested before both B actions.
                chunks(spaces_[0].count, [&](std::size_t a, std::size_t b) {
                    for (auto row = a; row < b; ++row) {
                        const auto full = plan_.ordinary_from_full[row];
                        std::copy_n(x_[1].data() + full * target_histories_, target_histories_,
                                    x_[0].data() + row * target_histories_);
                    }
                });
            }
            slots_ = plan_.target_slots;
        } else {
            local_transfer(0);
            x_[0].swap(local_);
        }
        ++steps_;
        history_ = std::min(steps_, std::max(std::size_t(1), radius_));
        histories_ = target_histories_;
        for (unsigned q = 0; q < 2; ++q) {
            std::size_t count = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)                                    \
    reduction(+ : count) if (threads_ > 1 && spaces_[q].count > 256)
#endif
            for (std::size_t row = 0; row < spaces_[q].count; ++row) {
                for (std::size_t j = 0; j < histories_; ++j)
                    if (x_[q][row * histories_ + j] != Complex(0)) {
                        ++count;
                        break;
                    }
            }
            nonzero_[q] = count;
        }
    }

    // Contract the zero auxiliary coefficient and return to the physical
    // basis, including the final symmetric system half-step.
    Matrix density() const {
        if (!steps_)
            return initial_;
        Matrix r(dimension_);
        const unsigned first =
            residual_ && settings_.residual_rule != HybridSettings::ResidualRule::global ? 1 : 0;
        for (unsigned q = first; q < 2; ++q)
            if (!x_[q].empty())
                for (std::size_t j = 0; j < histories_; ++j)
                    r.data[j % pairs_] += x_[q][j];
        return finish_ * r * finish_adjoint_;
    }
    double time() const {
        return steps_ * settings_.dt;
    }
    int threads() const {
        return threads_;
    }
    std::size_t local_radius() const {
        return radius_;
    }
    std::size_t state_count(unsigned degree) const {
        return degree < 2 ? spaces_[degree].count : 0;
    }
    std::size_t nonzero_state_count(unsigned degree) const {
        return degree < 2 ? nonzero_[degree] : 0;
    }
    double initialization_seconds() const {
        return initialization_seconds_;
    }
    std::size_t matrix_bytes() const {
        return (x_[0].capacity() + x_[1].capacity()) * sizeof(Complex);
    }
    std::size_t buffer_bytes() const {
        return (local_.capacity() + temporary_.capacity()) * sizeof(Complex);
    }
    std::size_t topology_bytes() const {
        std::size_t bytes = local_edges_.capacity() * sizeof(LocalEdge) +
                            transfer_.capacity() * sizeof(Complex) +
                            eta_.capacity() * sizeof(Complex);
        for (const auto *g : {&plan_.first, &plan_.one, &plan_.second})
            bytes +=
                g->offsets.capacity() * sizeof(std::size_t) + g->edges.capacity() * sizeof(Edge);
        for (const auto *map :
             {&plan_.carry[0], &plan_.carry[1], &plan_.first_to_zero, &plan_.ordinary_from_full})
            bytes += map->capacity() * sizeof(Index);
        return bytes + spaces_[0].bytes() + spaces_[1].bytes();
    }
    // Diagnostics including zero rows. In manuscript mode store 1 is the
    // complete family and store 0 is empty (fully local mode uses store 0).
    const std::vector<Complex> &auxiliary_values(unsigned degree) const {
        if (degree >= 2)
            throw std::out_of_range("Hybrid store index must be 0 or 1");
        return x_[degree];
    }
};
} // namespace dyson
