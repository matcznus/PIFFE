#include "hybrid.hpp"
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
using namespace dyson;
namespace {
using Key = std::vector<unsigned>;
using Polynomial = std::map<Key, Complex>;
struct Reference {
    Matrix density;
    std::map<Key, std::vector<Complex>> coefficients;
};
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
Complex eta(unsigned lag, double h, double g, double omega) {
    if (!lag)
        return g * g *
               Complex((1 - std::cos(omega * h)) / (omega * omega),
                       -(omega * h - std::sin(omega * h)) / (omega * omega));
    return 4 * g * g * std::pow(std::sin(omega * h / 2) / omega, 2) *
           std::exp(-I * (omega * lag * h));
}
bool admissible(const Key &k) {
    unsigned doubles = 0;
    for (unsigned j = 0; j < k.size(); j += 2) {
        const auto d = k[j] + k[j + 1];
        if (d > 2)
            return false;
        doubles += d == 2;
    }
    return doubles <= 1;
}
unsigned degree(const Key &k) {
    return std::accumulate(k.begin(), k.end(), 0U);
}

// Direct factorial-polynomial differentiation on each complete system path.
// Retain every past system index and auxiliary index in this reference. It
// does not use the solver's graphs, ranked spaces, or numerical eta integral.
Polynomial differential(const Polynomial &q, unsigned step, const std::vector<unsigned> &path,
                        const std::vector<double> &w, double h, unsigned radius, unsigned memory,
                        double g, double omega) {
    Polynomial out;
    const auto m = w.size();
    const auto pair = path[step];
    const double wa = w[pair / m], wb = w[pair % m];
    for (const auto &[key, value] : q) {
        for (unsigned branch = 0; branch < 2; ++branch) {
            auto dest = key;
            const auto pos = 2 * step + branch;
            ++dest[pos];
            out[dest] += (branch ? I * h * wb : -I * h * wa) * double(dest[pos]) * value;
        }
        for (unsigned k = 0; k < step; ++k) {
            const auto lag = step - k;
            if (lag <= radius || (memory && lag >= memory))
                continue;
            const auto e = eta(lag, h, g, omega);
            for (unsigned branch = 0; branch < 2; ++branch)
                if (key[2 * k + branch]) {
                    auto dest = key;
                    --dest[2 * k + branch];
                    // No source multiplicity in a factorial expansion.
                    out[dest] += (-I / h) * (wa - wb) * (branch ? std::conj(e) : e) * value;
                }
        }
    }
    return out;
}
Reference reference(const Matrix &hs, const Matrix &rho, const std::vector<double> &w,
                    HybridSettings s, unsigned n, double g, double omega) {
    const unsigned m = hs.n, pairs = m * m, memory = s.memory_steps;
    const unsigned radius = memory ? std::min(s.local_radius, s.memory_steps - 1) : s.local_radius;
    const unsigned cap = s.max_degree ? *s.max_degree : s.max_open;
    const bool bounded = s.max_degree.has_value() || cap;
    const auto half = expm((-I * s.dt / 2.) * hs), u = half * half,
               initial = half * rho * half.adjoint();
    const unsigned history = std::min(n, std::max(1U, radius));
    std::size_t paths = 1, width = 1;
    for (unsigned j = 0; j < n; ++j)
        paths *= pairs;
    for (unsigned j = 0; j < history; ++j)
        width *= pairs;
    Reference result{Matrix(m), {}};
    for (std::size_t p = 0; p < paths; ++p) {
        std::vector<unsigned> path(n);
        auto index = p;
        for (auto &x : path) {
            x = index % pairs;
            index /= pairs;
        }
        Complex weight = initial.data[path[0]];
        Polynomial a{{Key{}, Complex(1)}};
        for (unsigned step = 0; step < n; ++step) {
            const double wa = w[path[step] / m], wb = w[path[step] % m];
            if (step)
                weight *= u(path[step] / m, path[step - 1] / m) *
                          std::conj(u(path[step] % m, path[step - 1] % m));
            Complex near = 0;
            for (unsigned lag = 0; lag <= std::min(radius, step); ++lag) {
                if (!s.exact_self && !lag)
                    continue;
                const auto e = eta(lag, s.dt, g, omega);
                const auto old = path[step - lag];
                near += (wa - wb) * (e * w[old / m] - std::conj(e) * w[old % m]);
            }
            weight *= std::exp(-near);
            Polynomial q;
            for (const auto &[key, value] : a) {
                auto k = key;
                k.resize(2 * (step + 1));
                q[k] = value;
            }
            auto intermediate = q;
            for (const auto &[key, value] :
                 differential(q, step, path, w, s.dt, radius, memory, g, omega))
                intermediate[key] += value / 2.;
            for (auto it = intermediate.begin(); it != intermediate.end();) {
                const auto &k = it->first;
                if (!admissible(k) || k[2 * step] + k[2 * step + 1] > 1 ||
                    (bounded && degree(k) > cap + 1))
                    it = intermediate.erase(it);
                else
                    ++it;
            }
            a = q;
            if (!s.exact_self) {
                const auto e = eta(0, s.dt, g, omega);
                const auto self = (wa - wb) * (e * wa - std::conj(e) * wb);
                for (auto &[key, value] : a)
                    value *= Complex(1) - self;
            }
            for (const auto &[key, value] :
                 differential(intermediate, step, path, w, s.dt, radius, memory, g, omega))
                a[key] += value;
            for (auto it = a.begin(); it != a.end();) {
                const auto &k = it->first;
                bool expired = false;
                if (memory && step + 1 >= memory)
                    for (unsigned old = 0; old <= step + 1 - memory; ++old)
                        expired |= k[2 * old] || k[2 * old + 1];
                if (!admissible(k) || (bounded && degree(k) > cap) || expired ||
                    it->second == Complex(0))
                    it = a.erase(it);
                else
                    ++it;
            }
        }
        std::size_t suffix = 0, stride = 1;
        for (unsigned j = 0; j < history; ++j) {
            suffix += path[n - 1 - j] * stride;
            stride *= pairs;
        }
        for (const auto &[key, value] : a) {
            auto &values = result.coefficients[key];
            if (values.empty())
                values.resize(width);
            values[suffix] += weight * value;
        }
        const auto zero = a.find(Key(2 * n, 0));
        if (zero != a.end())
            result.density.data[path.back()] += weight * zero->second;
    }
    result.density = half * result.density * half.adjoint();
    return result;
}

double coefficient_error(const HybridSolver &solver, const Reference &ref, const HybridSettings &s,
                         unsigned n) {
    const bool residual =
        !(s.memory_steps && solver.local_radius() == s.memory_steps - 1) || !s.exact_self;
    const unsigned store = residual ? 1 : 0;
    const auto &values = solver.auxiliary_values(store);
    const auto rows = solver.state_count(store), width = values.size() / rows;
    double error = 0;
    // Ranked keys are used only to interpret the production output layout.
    // The reference above never uses this indexing implementation.
    const auto slots =
        s.memory_steps
            ? (s.prebuild_window ? s.memory_steps : std::min<std::size_t>(n, s.memory_steps))
            : n;
    detail::Space space;
    if (residual)
        space = detail::Space(slots, 1, s.max_degree.value_or(s.max_open),
                              s.memory_steps && slots == s.memory_steps, detail::Kind::persistent,
                              s.max_states, s.max_degree.has_value());
    require(rows == space.count, "Unexpected manuscript coefficient count");
    for (std::size_t row = 0; row < rows; ++row) {
        Key key(2 * n, 0);
        double factorial = 1;
        bool padding = false;
        if (residual) {
            detail::PackedKey packed;
            space.key(row, packed);
            for (std::size_t j = 0; j < slots; ++j) {
                const int old = int(n) - int(slots) + int(j);
                if (old < 0) {
                    padding |= packed[j] != 0;
                    continue;
                }
                const auto minus = (packed[j] >> 4) & 3, plus = (packed[j] >> 6) & 3;
                key[2 * old] = minus;
                key[2 * old + 1] = plus;
                if (minus == 2)
                    factorial *= 2;
                if (plus == 2)
                    factorial *= 2;
            }
        }
        const auto found = ref.coefficients.find(key);
        for (std::size_t j = 0; j < width; ++j) {
            const auto expected =
                padding || found == ref.coefficients.end() ? Complex(0) : found->second[j];
            error = std::max(error, std::abs(factorial * values[row * width + j] - expected));
        }
    }
    return error;
}
void polynomial_tests() {
    const auto hs = spin_hamiltonian(.31, .73);
    Matrix ws(2), rho(2);
    ws(0, 0) = .2;
    ws(1, 1) = 1.1;
    rho(0, 0) = .6;
    rho(1, 1) = .4;
    rho(0, 1) = Complex(.12, .09);
    rho(1, 0) = std::conj(rho(0, 1));
    const double g = .47, omega = 1.7;
    auto bath = [=](double t) { return g * g * std::exp(-I * omega * t); };
    double worst = 0;
    unsigned cases = 0;
    for (unsigned radius : {0, 1, 2})
        for (unsigned memory : {0, 2, 3, 5})
            for (int cap : {-1, 0, 1, 2, 3}) {
                HybridSettings s;
                s.dt = .13;
                s.local_radius = radius;
                s.memory_steps = memory;
                s.influence_panels = 64;
                if (cap >= 0)
                    s.max_degree = cap;
                HybridSolver prebuilt(hs, ws, rho, bath, s);
                s.prebuild_window = false;
                HybridSolver growing(hs, ws, rho, bath, s);
                for (unsigned n = 1; n <= 4; ++n) {
                    prebuilt.step();
                    growing.step();
                    const auto ref = reference(hs, rho, {.2, 1.1}, s, n, g, omega);
                    worst = std::max(worst, (prebuilt.density() - ref.density).norm());
                    worst = std::max(worst, coefficient_error(growing, ref, s, n));
                    s.prebuild_window = true;
                    worst = std::max(worst, coefficient_error(prebuilt, ref, s, n));
                    s.prebuild_window = false;
                    require((prebuilt.density() - growing.density()).norm() < 2e-13,
                            "Growing/prebuilt recurrence");
                    ++cases;
                }
            }
    // Also check the additive self-influence term of Section 2.
    HybridSettings s;
    s.dt = .13;
    s.local_radius = 0;
    s.memory_steps = 3;
    s.max_degree = 2;
    s.exact_self = false;
    s.influence_panels = 64;
    HybridSolver frods(hs, ws, rho, bath, s);
    for (unsigned n = 1; n <= 4; ++n) {
        frods.step();
        const auto ref = reference(hs, rho, {.2, 1.1}, s, n, g, omega);
        worst = std::max(worst, (frods.density() - ref.density).norm());
        worst = std::max(worst, coefficient_error(frods, ref, s, n));
        ++cases;
    }
    std::cout << "factorial_reference_cases=" << cases << " maximum_error=" << worst << '\n';
    require(worst < 3e-12, "Manuscript factorial coefficient equations");
}
void double_derivative_test() {
    Matrix hs(2), ws(2), rho(2);
    ws(0, 0) = 1;
    ws(1, 1) = -1;
    for (auto &z : rho.data)
        z = .5;
    HybridSettings s;
    s.dt = .2;
    s.local_radius = 0;
    s.memory_steps = 3;
    s.max_degree = 2;
    const double v = 4 * s.dt * s.dt, expected = .5 * std::exp(-v) * (1 - v + v * v / 2);
    for (auto rule :
         {HybridSettings::ResidualRule::manuscript, HybridSettings::ResidualRule::global,
          HybridSettings::ResidualRule::current_degrees}) {
        s.residual_rule = rule;
        HybridSolver solver(hs, ws, rho, [](double) { return Complex(1); }, s);
        solver.step();
        solver.step();
        const auto value = solver.density()(0, 1);
        const double target = rule == HybridSettings::ResidualRule::manuscript
                                  ? expected
                                  : .5 * std::exp(-v) * (1 - v);
        require(std::abs(value - Complex(target)) < 2e-15, "Two derivatives of a degree-two input");
        if (rule == HybridSettings::ResidualRule::manuscript)
            std::cout << "two_step_rho01=" << value << '\n';
    }
}
} // namespace
int main() {
    try {
        std::cout << std::setprecision(15);
        double_derivative_test();
        polynomial_tests();
        std::cout
            << "PASS: manuscript stages, all auxiliary coefficients, near/far split, memory expiration, D=0/1/2/3/unlimited, transient D+1\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
