#pragma once
#include "dyson_core.hpp"
#include "detail/ranked_space.hpp"
#include <chrono>
#include <exception>
#include <memory>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef DYSON_USE_BLAS
extern "C" void zgemm_(const char *, const char *, const int *, const int *, const int *,
                       const std::complex<double> *, const std::complex<double> *, const int *,
                       const std::complex<double> *, const int *, const std::complex<double> *,
                       std::complex<double> *, const int *);
#endif
// Original globally truncated Liouville P/Q/R solver (orders two and three).
// This is distinct from PIFFE and the paper's additive-self FRODS comparison.
namespace dyson {
class Solver {
    using Index = detail::Index;
    using Space = detail::Space;
    using Key = detail::PackedKey;
    using Kind = detail::Kind;
    static constexpr Index none = detail::none;
    struct Incoming {
        Index source, coefficient;
    };
    struct Graph {
        std::vector<Index> offsets;
        std::vector<Incoming> incoming;
    };
    struct Scratch {
        std::vector<Complex> minus, plus, closed, work1, work2;
    };
    struct Plan {
        std::vector<Index> carry[3], g0_to0, g0_to2, j0_to1, j0_to2, g1_to1, left_to2;
        Graph first0, second0, third0, first1, second1, first2, left0, right0, pair0;
    };
    Matrix hs_, ws_, half_, half_adjoint_, full_, full_adjoint_, coupling_[3];
    SolverSettings settings_;
    std::function<Complex(double)> correlation_;
    unsigned order_ = 2;
    int threads_ = 1;
    bool prebuild_ = true, zero_bath_ = false, ready_ = false;
    bool diagonal_[3] = {true, true, true};
    std::size_t steps_ = 0, slots_ = 0, entries_ = 0, plan_source_ = 0, plan_target_ = 0;
    std::size_t nonzero_[3] = {1, 0, 0};
    Space space_[3];
    Plan plan_;
    std::vector<Scratch> scratch_;
    std::vector<Complex> x_[3], out_[3], g0_, j0_, g1_, left0_, coefficients_;
    double initialization_seconds_ = 0, graph_seconds_ = 0;
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    }
    static bool is_zero(const Complex *p, std::size_t n) {
        for (std::size_t j = 0; j < n; ++j)
            if (p[j] != Complex(0.0))
                return false;
        return true;
    }
    static void add_scaled(Complex *dest, const Complex *src, std::size_t n, Complex c) {
        const double cr = c.real(), ci = c.imag();
        for (std::size_t j = 0; j < n; ++j) {
            const double re = src[j].real(), im = src[j].imag();
            dest[j] += Complex(cr * re - ci * im, cr * im + ci * re);
        }
    }
    static void multiply(const Complex *a, const Complex *b, Complex *c, std::size_t n) {
        if (n == 2) {
            c[0] = a[0] * b[0] + a[1] * b[2];
            c[1] = a[0] * b[1] + a[1] * b[3];
            c[2] = a[2] * b[0] + a[3] * b[2];
            c[3] = a[2] * b[1] + a[3] * b[3];
            return;
        }
#ifdef DYSON_USE_BLAS
        const int dimension = static_cast<int>(n);
        const Complex one = 1.0, zero = 0.0;
        // Row-major product through column-major BLAS: (AB)^T=B^T A^T.
        zgemm_("N", "N", &dimension, &dimension, &dimension, &one, b, &dimension, a, &dimension,
               &zero, c, &dimension);
#else
        std::fill_n(c, n * n, Complex(0.0));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t k = 0; k < n; ++k) {
                const Complex v = a[i * n + k];
                for (std::size_t j = 0; j < n; ++j)
                    c[i * n + j] += v * b[k * n + j];
            }
#endif
    }
    std::size_t conjugate(std::vector<Complex> &data, const Matrix &u, const Matrix &ud) {
        const auto rows = data.size() / entries_;
        std::size_t nonzero = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_) if (threads_ > 1 && rows > 256) reduction(+ : nonzero)
#endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto &tmp = scratch_[tid];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t row = 0; row < rows; ++row) {
                Complex *p = data.data() + row * entries_;
                if (is_zero(p, entries_))
                    continue;
                multiply(u.data.data(), p, tmp.work1.data(), hs_.n);
                multiply(tmp.work1.data(), ud.data.data(), tmp.work2.data(), hs_.n);
                std::copy(tmp.work2.begin(), tmp.work2.end(), p);
                nonzero += !is_zero(p, entries_);
            }
        }
        return nonzero;
    }
    // Exceptions must leave an OpenMP region on its controlling thread.
    // Fixed chunks also work with OMP_DYNAMIC and OMP_THREAD_LIMIT.
    template <class F> void chunks(std::size_t n, F work) const {
        constexpr std::size_t block = 256;
        std::exception_ptr error;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) if (threads_ > 1 && n > block)
#endif
        for (std::size_t start = 0; start < n; start += block) {
            try {
                work(start, std::min(n, start + block));
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(dyson_build_exception)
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
    // Exclusive scan with a small serial scan of block totals. Overflow is
    // checked in 64 bits before narrowing any graph offset.
    std::size_t scan(std::vector<Index> &offsets) const {
        constexpr std::size_t block = 4096;
        const std::size_t n = offsets.size() - 1, blocks = (n + block - 1) / block;
        std::vector<std::uint64_t> sums(blocks + 1, 0);
        chunks(blocks * 256, [&](std::size_t a, std::size_t b) {
            for (std::size_t q = a / 256; q < b / 256; ++q)
                for (std::size_t j = q * block; j < std::min(n, (q + 1) * block); ++j)
                    sums[q + 1] += offsets[j];
        });
        for (std::size_t q = 0; q < blocks; ++q)
            sums[q + 1] += sums[q];
        if (sums.back() >= none)
            throw std::runtime_error("Too many cached transitions");
        chunks(blocks * 256, [&](std::size_t a, std::size_t b) {
            for (std::size_t q = a / 256; q < b / 256; ++q) {
                auto sum = sums[q];
                for (std::size_t j = q * block; j < std::min(n, (q + 1) * block); ++j) {
                    const auto c = offsets[j];
                    offsets[j] = static_cast<Index>(sum);
                    sum += c;
                }
            }
        });
        offsets[n] = static_cast<Index>(sums.back());
        return sums.back();
    }
    void apply(const std::vector<Complex> &source, const Graph &graph, std::vector<Complex> &dest,
               unsigned node = 1, double factor = 1.0) {
        const auto rows = graph.offsets.size() - 1;
        const double h = settings_.dt * factor;
        const auto &w = coupling_[node];
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_) if (threads_ > 1 && rows > 256)
#endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto &tmp = scratch_[tid];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t row = 0; row < rows; ++row) {
                const auto begin = graph.offsets[row], end = graph.offsets[row + 1];
                if (begin == end)
                    continue;
                std::fill(tmp.minus.begin(), tmp.minus.end(), Complex(0));
                std::fill(tmp.plus.begin(), tmp.plus.end(), Complex(0));
                std::fill(tmp.closed.begin(), tmp.closed.end(), Complex(0));
                for (Index j = begin; j < end; ++j) {
                    const auto &e = graph.incoming[j];
                    const auto *x = source.data() + e.source * entries_;
                    if (e.coefficient == none)
                        add_scaled(tmp.minus.data(), x, entries_, 1.0);
                    else if (e.coefficient == none - 1)
                        add_scaled(tmp.plus.data(), x, entries_, 1.0);
                    else
                        add_scaled(tmp.closed.data(), x, entries_, coefficients_[e.coefficient]);
                }
                auto *out = dest.data() + row * entries_;
                if (diagonal_[node]) {
                    for (std::size_t i = 0; i < hs_.n; ++i)
                        for (std::size_t j = 0; j < hs_.n; ++j) {
                            const auto k = i * hs_.n + j;
                            out[k] += (-I * h * w(i, i)) * (tmp.minus[k] + tmp.closed[k]) +
                                      (I * h * w(j, j)) * (tmp.plus[k] + tmp.closed[k]);
                        }
                } else {
                    for (std::size_t j = 0; j < entries_; ++j) {
                        tmp.minus[j] += tmp.closed[j];
                        tmp.plus[j] += tmp.closed[j];
                    }
                    multiply(w.data.data(), tmp.minus.data(), tmp.work1.data(), hs_.n);
                    multiply(tmp.plus.data(), w.data.data(), tmp.work2.data(), hs_.n);
                    for (std::size_t j = 0; j < entries_; ++j)
                        out[j] += (-I * h) * (tmp.work1[j] - tmp.work2[j]);
                }
            }
        }
    }
    void clear(std::vector<Complex> &data) const {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                                          \
    num_threads(threads_) if (threads_ > 1 && data.size() > 4096)
#endif
        for (std::size_t j = 0; j < data.size(); ++j)
            data[j] = Complex(0);
    }
    void pass(const std::vector<Complex> &source, const std::vector<Index> &map,
              std::vector<Complex> &dest, double factor = 1) const {
        // Identity and shift maps are injective. Different workers own distinct destinations.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                                          \
    num_threads(threads_) if (threads_ > 1 && map.size() > 256)
#endif
        for (std::size_t row = 0; row < map.size(); ++row)
            if (map[row] != none)
                add_scaled(dest.data() + map[row] * entries_, source.data() + row * entries_,
                           entries_, factor);
    }
    Space persistent(std::size_t n, unsigned q) const {
        return Space(n, q, settings_.max_open,
                     settings_.memory_steps && n == settings_.memory_steps, Kind::persistent,
                     settings_.max_states);
    }
    Space temporary(std::size_t n, Kind kind) const {
        return Space(n, 0, settings_.max_open, false, kind, settings_.max_states);
    }
    void source_key(const Space &source, std::size_t row, bool shift, Key &key) const {
        source.key(row, key);
        if (shift) {
            if (source.slots == settings_.memory_steps && settings_.memory_steps)
                key.erase(key.begin());
            key.push_back(0);
        }
    }
    template <class Emit>
    void transitions(Key &key, const Space &dest, unsigned node, std::size_t cap, Emit emit) const {
        std::size_t count = 0;
        for (auto code : key)
            for (unsigned pos = 0; pos < 3; ++pos) {
                const auto v = (code >> (4 * pos)) & 15;
                count += (v & 3) + (v >> 2);
            }
        auto &last = key.back();
        const auto original = last;
        const auto v = (last >> (4 * node)) & 15;
        if (!cap || count < cap)
            for (unsigned branch = 0; branch < 2; ++branch) {
                if ((branch ? (v >> 2) : (v & 3)) == 3)
                    continue;
                last = static_cast<std::uint16_t>(original + ((branch ? 4 : 1) << (4 * node)));
                const auto target = dest.find(key);
                if (target != none)
                    emit(target, branch ? none - 1 : none);
            }
        last = original;
        if (!cap || count <= cap + 1)
            for (std::size_t j = 0; j < key.size(); ++j) {
                const auto code = key[j];
                if (!code)
                    continue;
                for (unsigned pos = 0; pos < 3; ++pos) {
                    const auto occupancy = (code >> (4 * pos)) & 15;
                    if (!occupancy)
                        continue;
                    const auto lag =
                        4 * static_cast<long>(key.size() - 1 - j) + static_cast<long>(node) - pos;
                    if (lag < 0)
                        throw std::logic_error("Insertion precedes an existing vertex");
                    if (settings_.memory_steps &&
                        static_cast<std::size_t>(lag) > 4 * (settings_.memory_steps - 1))
                        continue;
                    for (unsigned branch = 0; branch < 2; ++branch) {
                        const auto mult = branch ? (occupancy >> 2) : (occupancy & 3);
                        if (!mult)
                            continue;
                        key[j] = static_cast<std::uint16_t>(code - ((branch ? 4 : 1) << (4 * pos)));
                        const auto target = dest.find(key);
                        if (target != none)
                            emit(target, static_cast<Index>(6 * lag + 3 * branch + mult - 1));
                    }
                }
                key[j] = code;
            }
    }
    // Direct two-pass CSR construction. No outgoing graph, hash table, or state-key list.
    void graph(const Space &source, const Space &dest, Graph &graph, unsigned node, std::size_t cap,
               bool shift) {
        const auto start = Clock::now();
        graph.offsets.assign(dest.count + 1, 0);
        chunks(source.count, [&](std::size_t a, std::size_t b) {
            Key key;
            for (auto row = a; row < b; ++row) {
                source_key(source, row, shift, key);
                transitions(key, dest, node, cap, [&](Index target, Index) {
#ifdef _OPENMP
#pragma omp atomic update
#endif
                    ++graph.offsets[target];
                });
            }
        });
        const auto total = scan(graph.offsets);
        auto cursor = graph.offsets;
        graph.incoming.resize(total);
        chunks(source.count, [&](std::size_t a, std::size_t b) {
            Key key;
            for (auto row = a; row < b; ++row) {
                source_key(source, row, shift, key);
                transitions(key, dest, node, cap, [&](Index target, Index coefficient) {
                    Index at;
#ifdef _OPENMP
#pragma omp atomic capture
#endif
                    {
                        at = cursor[target];
                        ++cursor[target];
                    }
                    graph.incoming[at] = {static_cast<Index>(row), coefficient};
                });
            }
        });
        // Atomics choose storage only. Restore a schedule-independent summation order.
        chunks(dest.count, [&](std::size_t a, std::size_t b) {
            for (auto row = a; row < b; ++row)
                std::sort(graph.incoming.begin() + graph.offsets[row],
                          graph.incoming.begin() + graph.offsets[row + 1],
                          [](const Incoming &x, const Incoming &y) {
                              return x.source < y.source ||
                                     (x.source == y.source && x.coefficient > y.coefficient);
                          });
        });
        graph_seconds_ += elapsed(start);
    }
    std::vector<Index> mapping(const Space &source, const Space &dest, bool shift = false) const {
        std::vector<Index> map(source.count, none);
        chunks(source.count, [&](std::size_t a, std::size_t b) {
            Key key;
            for (auto row = a; row < b; ++row) {
                source_key(source, row, shift, key);
                map[row] = dest.find(key);
            }
        });
        return map;
    }
    void resize(std::vector<Complex> &data, std::size_t count) const {
        if (count > data.max_size() / entries_)
            throw std::length_error("Matrix buffer size overflow");
        data.resize(count * entries_);
    }
    void build_plan(std::size_t n) {
        Space next[3];
        for (unsigned q = 0; q < order_; ++q)
            next[q] = persistent(n, q);
        const Space g0 = temporary(n, Kind::first_zero);
        const auto cap = settings_.max_open, extra = cap ? cap + 1 : 0;
        Plan plan;
        for (unsigned q = 0; q < order_; ++q)
            plan.carry[q] = mapping(space_[q], next[q], true);
        graph(space_[0], g0, plan.first0, 1, extra, true);
        plan.g0_to0 = mapping(g0, next[0]);
        if (order_ == 2) {
            graph(space_[1], next[1], plan.first1, 1, cap, true);
            graph(g0, next[1], plan.second0, 1, cap, false);
        } else {
            const Space j0 = temporary(n, Kind::second_zero), g1 = temporary(n, Kind::first_one),
                        left = temporary(n, Kind::left_zero);
            graph(g0, j0, plan.second0, 1, extra, false);
            graph(j0, next[2], plan.third0, 1, cap, false);
            graph(space_[1], g1, plan.first1, 1, extra, true);
            graph(g1, next[2], plan.second1, 1, cap, false);
            graph(space_[2], next[2], plan.first2, 1, cap, true);
            graph(space_[0], left, plan.left0, 0, extra, true);
            graph(left, next[2], plan.pair0, 2, cap, false);
            graph(space_[0], next[2], plan.right0, 2, cap, true);
            plan.g0_to2 = mapping(g0, next[2]);
            plan.j0_to1 = mapping(j0, next[1]);
            plan.j0_to2 = mapping(j0, next[2]);
            plan.g1_to1 = mapping(g1, next[1]);
            plan.left_to2 = mapping(left, next[2]);
            resize(j0_, j0.count);
            resize(g1_, g1.count);
            resize(left0_, left.count);
        }
        resize(g0_, g0.count);
        for (unsigned q = 0; q < order_; ++q) {
            space_[q] = std::move(next[q]);
            resize(out_[q], space_[q].count);
        }
        plan_ = std::move(plan);
        plan_source_ = slots_;
        plan_target_ = n;
        ready_ = true;
    }
    void prepare_next() {
        if (zero_bath_)
            return;
        if (ready_ && slots_ == plan_source_ && slots_ == plan_target_)
            return;
        const auto started = Clock::now();
        if (prebuild_ && steps_ == 0 && settings_.memory_steps && !ready_) {
            slots_ = settings_.memory_steps;
            for (unsigned q = 0; q < order_; ++q) {
                space_[q] = persistent(slots_, q);
                resize(x_[q], space_[q].count);
            }
        }
        const auto n =
            settings_.memory_steps ? std::min(slots_ + 1, settings_.memory_steps) : slots_ + 1;
        if (n > (none - 2) / 24)
            throw std::length_error("Memory window exceeds coefficient index limit");
        while (coefficients_.size() < 6 * (4 * n + 1)) {
            const auto lag = coefficients_.size() / 6;
            const auto c = correlation_(settings_.dt * lag / 4.0);
            if (!std::isfinite(c.real()) || !std::isfinite(c.imag()))
                throw std::runtime_error("Nonfinite bath correlation");
            for (unsigned branch = 0; branch < 2; ++branch)
                for (unsigned mult = 1; mult <= 3; ++mult)
                    coefficients_.push_back(double(mult) * (branch ? std::conj(c) : c));
        }
        if (!ready_ || plan_source_ != slots_ || plan_target_ != n)
            build_plan(n);
        initialization_seconds_ += elapsed(started);
    }

  public:
    Solver(Matrix hs, Matrix ws, Matrix initial, std::function<Complex(double)> correlation,
           SolverSettings settings = {}, unsigned order = 2, int threads = 1,
           bool prebuild_window = true)
        : hs_(std::move(hs)), ws_(std::move(ws)), settings_(settings),
          correlation_(std::move(correlation)), order_(order), prebuild_(prebuild_window),
          entries_(hs_.n * hs_.n) {
        if (order != 2 && order != 3)
            throw std::invalid_argument("order must be 2 or 3");
        if (threads < 0)
            throw std::invalid_argument("threads must be nonnegative");
#ifdef _OPENMP
        threads_ = threads == 0 ? omp_get_max_threads() : threads;
#else
        if (threads > 1)
            throw std::invalid_argument("Rebuild with OpenMP to use multiple threads");
        threads_ = 1;
#endif
        if (hs_.n == 0 || hs_.n != ws_.n || initial.n != hs_.n || !(settings.dt > 0) ||
            !std::isfinite(settings.dt) || !settings.max_states || settings.max_states >= none ||
            settings.max_open >= std::numeric_limits<std::size_t>::max() - 1)
            throw std::invalid_argument("Invalid dimensions, time step or state/vertex limit");
        for (const auto *a : {&hs_, &ws_, &initial})
            if (!finite(*a) || (a->adjoint() - *a).norm() > 1e-11 * std::max(1.0, a->norm()))
                throw std::invalid_argument(
                    "H_s, W_s and initial density must be finite and Hermitian");
        if (std::abs(initial.trace() - Complex(1)) > 1e-11)
            throw std::invalid_argument("Initial density must have unit trace");
        const auto c = correlation_(0);
        if (!std::isfinite(c.real()) || !std::isfinite(c.imag()) || c.real() < 0 ||
            std::abs(c.imag()) > 1e-12 * std::max(1.0, std::abs(c)))
            throw std::invalid_argument("C(0) must be finite, real and nonnegative");
        zero_bath_ = c == Complex(0);
        half_ = expm((-I * settings.dt / 2.0) * hs_);
        half_adjoint_ = half_.adjoint();
        full_ = half_ * half_;
        full_adjoint_ = full_.adjoint();
        coupling_[1] = ws_;
        if (order_ == 3) {
            const auto quarter = expm((-I * settings.dt / 4.0) * hs_);
            coupling_[0] = quarter * ws_ * quarter.adjoint();
            coupling_[2] = quarter.adjoint() * ws_ * quarter;
        }
        for (unsigned k = 0; k < 3; ++k)
            for (std::size_t i = 0; i < coupling_[k].n; ++i)
                for (std::size_t j = 0; j < coupling_[k].n; ++j)
                    if (i != j && coupling_[k](i, j) != Complex(0))
                        diagonal_[k] = false;
        set_threads(threads_);
        x_[0] = (half_ * initial * half_adjoint_).data;
        for (unsigned q = 1; q < order_; ++q)
            x_[q].resize(entries_);
        nonzero_[0] = !is_zero(x_[0].data(), entries_);
    }
    void set_threads(int threads) {
        if (threads < 1)
            throw std::invalid_argument("set_threads needs a positive count");
#ifndef _OPENMP
        if (threads > 1)
            throw std::invalid_argument("OpenMP is unavailable");
#endif
        scratch_.resize(threads);
        for (auto &tmp : scratch_)
            for (auto *v : {&tmp.minus, &tmp.plus, &tmp.closed, &tmp.work1, &tmp.work2})
                v->resize(entries_);
        threads_ = threads;
    }
    void prepare() {
        if (!zero_bath_ && (!prebuild_ || !settings_.memory_steps))
            throw std::logic_error("prepare requires a prebuilt finite window");
        prepare_next();
    }
    void step() {
        if (zero_bath_) {
            nonzero_[0] = conjugate(x_[0], full_, full_adjoint_);
            ++steps_;
            return;
        }
        prepare_next();
        for (unsigned q = 0; q < order_; ++q)
            clear(out_[q]);
        clear(g0_);
        if (order_ == 3) {
            clear(j0_);
            clear(g1_);
            clear(left0_);
        }
        for (unsigned q = 0; q < order_; ++q)
            pass(x_[q], plan_.carry[q], out_[q]);
        apply(x_[0], plan_.first0, g0_);
        pass(g0_, plan_.g0_to0, out_[0]);
        if (order_ == 2) {
            apply(x_[1], plan_.first1, out_[1]);
            apply(g0_, plan_.second0, out_[1], 1, 0.5);
        } else {
            apply(g0_, plan_.second0, j0_);
            pass(j0_, plan_.j0_to1, out_[1], 0.5);
            apply(x_[1], plan_.first1, g1_);
            pass(g1_, plan_.g1_to1, out_[1]);
            apply(x_[2], plan_.first2, out_[2]);
            apply(g1_, plan_.second1, out_[2], 1, 0.5);
            apply(x_[0], plan_.left0, left0_, 0);
            pass(left0_, plan_.left_to2, out_[2], 2.0 / 3.0);
            pass(g0_, plan_.g0_to2, out_[2], -4.0 / 3.0);
            apply(x_[0], plan_.right0, out_[2], 2, 2.0 / 3.0);
            apply(left0_, plan_.pair0, out_[2], 2, 1.0 / 3.0);
            pass(j0_, plan_.j0_to2, out_[2], -1.0 / 3.0);
            apply(j0_, plan_.third0, out_[2], 1, 1.0 / 6.0);
        }
        for (unsigned q = 0; q < order_; ++q) {
            nonzero_[q] = conjugate(out_[q], full_, full_adjoint_);
            x_[q].swap(out_[q]);
            out_[q].resize(x_[q].size());
        }
        slots_ = plan_target_;
        ++steps_;
    }
    Matrix density() const {
        Matrix z(hs_.n);
        for (unsigned q = 0; q < order_; ++q)
            for (std::size_t j = 0; j < entries_; ++j)
                z.data[j] += x_[q][j];
        return half_adjoint_ * z * half_;
    }
    unsigned order() const {
        return order_;
    }
    int threads() const {
        return threads_;
    }
    std::size_t steps() const {
        return steps_;
    }
    double time() const {
        return settings_.dt * steps_;
    }
    std::size_t state_count(unsigned q) const {
        if (q >= order_)
            throw std::out_of_range("Invalid correction degree");
        return zero_bath_ ? (q == 0 ? 1 : 0) : space_[q].count;
    }
    std::size_t nonzero_state_count(unsigned q) const {
        if (q >= order_)
            throw std::out_of_range("Invalid correction degree");
        return nonzero_[q];
    }
    double initialization_seconds() const {
        return initialization_seconds_;
    }
    double graph_build_seconds() const {
        return graph_seconds_;
    }
    std::size_t matrix_bytes() const {
        std::size_t n = 0;
        for (unsigned q = 0; q < order_; ++q)
            n += state_count(q);
        return n * entries_ * sizeof(Complex);
    }
    std::size_t buffer_bytes() const {
        std::size_t n = g0_.capacity() + j0_.capacity() + g1_.capacity() + left0_.capacity();
        for (unsigned q = 0; q < order_; ++q)
            n += x_[q].capacity() + out_[q].capacity();
        return n * sizeof(Complex);
    }
    std::size_t topology_bytes() const {
        std::size_t bytes = 0;
        for (const auto &map : plan_.carry)
            bytes += map.size() * sizeof(Index);
        for (const auto *map : {&plan_.g0_to0, &plan_.g0_to2, &plan_.j0_to1, &plan_.j0_to2,
                                &plan_.g1_to1, &plan_.left_to2})
            bytes += map->size() * sizeof(Index);
        for (const auto *g :
             {&plan_.first0, &plan_.second0, &plan_.third0, &plan_.first1, &plan_.second1,
              &plan_.first2, &plan_.left0, &plan_.right0, &plan_.pair0})
            bytes += g->offsets.size() * sizeof(Index) + g->incoming.size() * sizeof(Incoming);
        return bytes;
    }
    // Diagnostic export only; keys have three bytes per interval: left, mid, right.
    std::vector<std::pair<std::string, Matrix>> export_states(unsigned q) const {
        if (q >= order_)
            throw std::out_of_range("Invalid correction degree");
        std::vector<std::pair<std::string, Matrix>> result;
        Key key;
        for (std::size_t row = 0; row < space_[q].count; ++row) {
            const auto *p = x_[q].data() + row * entries_;
            if (is_zero(p, entries_))
                continue;
            space_[q].key(row, key);
            std::string unpacked(3 * key.size(), 0);
            for (std::size_t j = 0; j < key.size(); ++j)
                for (unsigned k = 0; k < 3; ++k)
                    unpacked[3 * j + k] = static_cast<char>((key[j] >> (4 * k)) & 15);
            Matrix z(hs_.n);
            std::copy_n(p, entries_, z.data.begin());
            result.emplace_back(std::move(unpacked), half_adjoint_ * z * half_);
        }
        return result;
    }
};
} // namespace dyson
