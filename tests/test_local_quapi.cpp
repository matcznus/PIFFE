#include "hybrid.hpp"
#include <iostream>
#include <iomanip>
using namespace dyson;
static void require(bool b, const char *why) {
    if (!b)
        throw std::runtime_error(why);
}
static void close(const Matrix &a, const Matrix &b, double tol, const char *why) {
    if ((a - b).norm() > tol)
        throw std::runtime_error(std::string(why) + ": " + std::to_string((a - b).norm()));
}
static Complex eta(unsigned lag, double h, double g, double w) {
    if (!lag)
        return g * g *
               Complex((1 - std::cos(w * h)) / (w * w), -(w * h - std::sin(w * h)) / (w * w));
    return 4 * g * g * std::pow(std::sin(w * h / 2) / w, 2) * std::exp(-I * (w * lag * h));
}
// Independent multigraph enumeration at every complete system path. Each edge
// multiplicity contributes (-V_jk)^m/m!. The chronological input test and the
// completed crossing cap select graphs without using any auxiliary recurrence.
static Matrix reference(const Matrix &hs, const Matrix &rho, const std::vector<double> &w, double h,
                        unsigned n, unsigned radius, unsigned K, unsigned D, bool self, double g,
                        double omega) {
    const auto half = expm((-I * h / 2.) * hs), u = half * half;
    const auto initial = half * rho * half.adjoint();
    Matrix result(2);
    unsigned paths = 1;
    for (unsigned j = 0; j < n; ++j)
        paths *= 4;
    for (unsigned path = 0; path < paths; ++path) {
        std::vector<unsigned> x(n), degree(n, 0);
        auto k = path;
        for (auto &v : x) {
            v = k % 4;
            k /= 4;
        }
        Complex weight = initial.data[x[0]], local = 0;
        std::vector<Complex> loops(n), cov(n * n);
        std::vector<std::pair<unsigned, unsigned>> edges;
        std::vector<unsigned> mult(n * n, 0);
        for (unsigned j = 0; j < n; ++j) {
            if (j)
                weight *= u(x[j] / 2, x[j - 1] / 2) * std::conj(u(x[j] % 2, x[j - 1] % 2));
            for (unsigned a = 0; a <= j; ++a) {
                unsigned lag = j - a;
                if (K && lag >= K)
                    continue;
                auto e = eta(lag, h, g, omega);
                auto v =
                    (w[x[j] / 2] - w[x[j] % 2]) * (e * w[x[a] / 2] - std::conj(e) * w[x[a] % 2]);
                if (!lag)
                    loops[j] = v;
                if (lag <= radius) {
                    if (lag || self)
                        local += v;
                } else {
                    edges.push_back({a, j});
                    cov[a * n + j] = -v;
                }
            }
        }
        Complex residual = 0;
        auto enumerate = [&](auto &&recur, unsigned index, Complex value) -> void {
            if (index == edges.size()) {
                for (unsigned j = 0; j < n; ++j) {
                    unsigned crossings = 0;
                    for (unsigned a = 0; a < j; ++a) {
                        unsigned open = 0;
                        for (unsigned b = j; b < n; ++b)
                            open += mult[a * n + b];
                        if (degree[j] == 2 && open > 1)
                            return;
                    }
                    for (unsigned a = 0; a <= j; ++a)
                        for (unsigned b = j + 1; b < n; ++b)
                            crossings += mult[a * n + b];
                    if (D && crossings > D)
                        return;
                    if (!self && degree[j] == 0)
                        value *= Complex(1) - loops[j];
                }
                residual += value;
                return;
            }
            auto [a, b] = edges[index];
            auto v = value;
            for (unsigned m = 0; m <= 2 && degree[a] + m <= 2 && degree[b] + m <= 2; ++m) {
                mult[a * n + b] = m;
                degree[a] += m;
                degree[b] += m;
                recur(recur, index + 1, v);
                degree[a] -= m;
                degree[b] -= m;
                v *= cov[a * n + b] / double(m + 1);
            }
            mult[a * n + b] = 0;
        };
        enumerate(enumerate, 0, Complex(1));
        result.data[x.back()] += weight * std::exp(-local) * residual;
    }
    return half * result * half.adjoint();
}
static Matrix coherent() {
    Matrix r(2);
    r(0, 0) = .6;
    r(1, 1) = .4;
    r(0, 1) = Complex(.12, .09);
    r(1, 0) = std::conj(r(0, 1));
    return r;
}
static Matrix kron(const Matrix &a, const Matrix &b) {
    Matrix c(a.n * b.n);
    for (unsigned i = 0; i < a.n; ++i)
        for (unsigned j = 0; j < a.n; ++j)
            for (unsigned k = 0; k < b.n; ++k)
                for (unsigned l = 0; l < b.n; ++l)
                    c(i * b.n + k, j * b.n + l) = a(i, j) * b(k, l);
    return c;
}
static Matrix exact(double t, double g, double omega, unsigned nb) {
    Matrix hb(nb), wb(nb), vac(nb);
    vac(0, 0) = 1;
    for (unsigned j = 0; j < nb; ++j) {
        hb(j, j) = omega * j;
        if (j + 1 < nb)
            wb(j, j + 1) = wb(j + 1, j) = g * std::sqrt(j + 1.);
    }
    auto H = kron(spin_hamiltonian(.3, .8), Matrix::identity(nb)) + kron(Matrix::identity(2), hb) +
             kron(spin_coupling(), wb);
    auto u = expm((-I * t) * H), r = u * kron(coherent(), vac) * u.adjoint();
    Matrix out(2);
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned k = 0; k < nb; ++k)
                out(i, j) += r(i * nb + k, j * nb + k);
    return out;
}
int main() {
    try {
        const auto hs = spin_hamiltonian(.31, .73), rho = coherent();
        Matrix w(2);
        w(0, 0) = .2;
        w(1, 1) = 1.1;
        const double h = .13, g = .47, omega = 1.7;
        auto bath = [=](double t) { return g * g * std::exp(-I * omega * t); };
        for (unsigned method : {1, 2, 3, 4})
            for (unsigned K : {0, 1, 3})
                for (unsigned D : {0, 1, 2}) {
                    HybridSettings s;
                    s.dt = h;
                    s.local_radius = method < 3 ? 0 : method - 2;
                    s.exact_self = method != 1;
                    s.memory_steps = K;
                    s.max_open = D;
                    s.influence_panels = 64;
                    s.residual_rule = HybridSettings::ResidualRule::current_degrees;
                    HybridSolver a(hs, w, rho, bath, s);
                    s.prebuild_window = false;
                    HybridSolver b(hs, w, rho, bath, s);
                    for (unsigned n = 1; n <= 4; ++n) {
                        a.step();
                        b.step();
                        close(a.density(), b.density(), 3e-12, "growing/prebuilt");
                        close(a.density(),
                              reference(hs, rho, {.2, 1.1}, h, n, s.local_radius, K, D,
                                        s.exact_self, g, omega),
                              3e-12, "conditional multigraph");
                    }
                }
        std::cout
            << "PASS: independent multigraph sums, Methods 1/2/3, finite/full memory, D=0/1/2, transient D+1, asymmetric coupling\n";
        // Four cells already allow a chain with two degree-two cells, each made
        // admissible after the previous cell has only one open endpoint remaining.
        HybridSettings s;
        s.dt = h;
        s.memory_steps = 6;
        s.max_open = 3;
        s.residual_rule = HybridSettings::ResidualRule::current_degrees;
        for (bool self : {false, true})
            for (unsigned radius : {0, 1, 2}) {
                if (!self && radius)
                    continue;
                s.exact_self = self;
                s.local_radius = radius;
                HybridSolver a(hs, w, rho, bath, s, 1);
#ifdef _OPENMP
                HybridSolver b(hs, w, rho, bath, s, 4);
#else
                HybridSolver b(hs, w, rho, bath, s, 1);
#endif
                for (int n = 0; n < 8; ++n) {
                    a.step();
                    b.step();
                    for (unsigned q = 0; q < 2; ++q)
                        require(a.auxiliary_values(q) == b.auxiliary_values(q),
                                "thread determinism");
                }
            }
        std::cout << "PASS: bitwise 1/4-worker conditional auxiliary arrays\n";
        auto truth = exact(.4, .25, 1.3, 8);
        close(truth, exact(.4, .25, 1.3, 10), 3e-14, "oscillator dimension");
        for (unsigned method : {1, 2, 3}) {
            double errors[3];
            unsigned j = 0;
            for (unsigned n : {4, 8, 16}) {
                HybridSettings c;
                c.dt = .4 / n;
                c.max_open = 4;
                c.local_radius = method == 3 ? 2 : 0;
                c.exact_self = method != 1;
                c.residual_rule = HybridSettings::ResidualRule::current_degrees;
                HybridSolver a(
                    spin_hamiltonian(.3, .8), spin_coupling(), coherent(),
                    [](double t) { return .25 * .25 * std::exp(-I * 1.3 * t); }, c);
                for (unsigned k = 0; k < n; ++k)
                    a.step();
                errors[j++] = (a.density() - truth).norm();
            }
            double p = std::log2(errors[1] / errors[2]);
            require(p > 1.8 && p < 2.3, "second order convergence");
            std::cout << std::setprecision(12) << "method=" << method
                      << " oscillator errors=" << errors[0] << "," << errors[1] << "," << errors[2]
                      << " order=" << p << "\n";
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
