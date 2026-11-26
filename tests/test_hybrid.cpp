#include "hybrid.hpp"
#include <iomanip>
#include <iostream>
using namespace dyson;
namespace {
int test_threads(int requested) {
#ifdef _OPENMP
    return requested;
#else
    (void)requested;
    return 1;
#endif
}
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
void close(const Matrix &a, const Matrix &b, double tolerance, const std::string &message) {
    const double error = (a - b).norm();
    if (!(error <= tolerance))
        throw std::runtime_error(message + " error=" + std::to_string(error));
}
Matrix coherent() {
    Matrix r(2);
    r(0, 0) = 0.6;
    r(1, 1) = 0.4;
    r(0, 1) = Complex(0.12, 0.09);
    r(1, 0) = std::conj(r(0, 1));
    return r;
}
Complex oscillator_eta(std::size_t lag, double h, double g, double omega) {
    if (!lag)
        return g * g *
               Complex((1 - std::cos(omega * h)) / (omega * omega),
                       -(omega * h - std::sin(omega * h)) / (omega * omega));
    return 4 * g * g * std::pow(std::sin(omega * h / 2) / omega, 2) *
           std::exp(-I * (omega * lag * h));
}
// Independent reference: sum every system path, then directly Wick-pair scalar
// residual variables. No auxiliary graph, endpoint labels, or solver eta routine.
Matrix paths(const Matrix &hs, const Matrix &rho, const std::vector<double> &w, double h,
             std::size_t n, std::size_t radius, std::size_t memory, double g, double omega,
             bool exact = false, std::size_t cap = 0) {
    const auto m = hs.n, q = m * m;
    const auto half = expm((-I * h / 2.0) * hs), u = half * half;
    const auto initial = half * rho * half.adjoint();
    Matrix result(m);
    std::vector<std::size_t> path(n);
    std::size_t count = 1;
    for (std::size_t j = 0; j < n; ++j)
        count *= q;
    std::vector<Complex> cov(n * n);
    std::vector<std::size_t> crossings(n, 0);
    auto wick = [&](auto &&self, std::vector<std::size_t> vertices) -> Complex {
        if (vertices.empty())
            return 1;
        if (vertices.size() % 2)
            return 0;
        const auto a = vertices.back();
        vertices.pop_back();
        Complex sum = 0;
        for (std::size_t j = 0; j < vertices.size(); ++j) {
            const auto factor = cov[a * n + vertices[j]];
            if (factor == Complex(0))
                continue;
            const auto b = vertices[j];
            bool allowed = true;
            for (auto k = std::min(a, b); k < std::max(a, b); ++k) {
                ++crossings[k];
                if (cap && crossings[k] > cap)
                    allowed = false;
            }
            auto remaining = vertices;
            remaining.erase(remaining.begin() + j);
            if (allowed)
                sum += factor * self(self, std::move(remaining));
            for (auto k = std::min(a, b); k < std::max(a, b); ++k)
                --crossings[k];
        }
        return sum;
    };
    for (std::size_t index = 0; index < count; ++index) {
        auto key = index;
        for (auto &x : path) {
            x = key % q;
            key /= q;
        }
        Complex weight = initial.data[path[0]], local = 0, far = 0;
        std::fill(cov.begin(), cov.end(), Complex(0));
        for (std::size_t j = 0; j < n; ++j) {
            if (j)
                weight *=
                    u(path[j] / m, path[j - 1] / m) * std::conj(u(path[j] % m, path[j - 1] % m));
            for (std::size_t k = 0; k <= j; ++k) {
                const auto lag = j - k;
                if (memory && lag >= memory)
                    continue;
                const auto eta = oscillator_eta(lag, h, g, omega);
                const auto v = (w[path[j] / m] - w[path[j] % m]) *
                               (eta * w[path[k] / m] - std::conj(eta) * w[path[k] % m]);
                if (lag <= radius)
                    local += v;
                else {
                    far += v;
                    cov[j * n + k] = cov[k * n + j] = -v;
                }
            }
        }
        Complex residual = 0;
        if (exact)
            residual = std::exp(-far);
        else {
            auto enumerate = [&](auto &&self, std::size_t j, bool used,
                                 std::vector<std::size_t> &vertices, double coefficient) -> void {
                if (j == n) {
                    residual += coefficient * wick(wick, vertices);
                    return;
                }
                self(self, j + 1, used, vertices, coefficient);
                vertices.push_back(j);
                self(self, j + 1, used, vertices, coefficient);
                if (!used) {
                    vertices.push_back(j);
                    self(self, j + 1, true, vertices, 0.5 * coefficient);
                    vertices.pop_back();
                }
                vertices.pop_back();
            };
            std::vector<std::size_t> vertices;
            enumerate(enumerate, 0, false, vertices, 1);
        }
        result.data[path.back()] += weight * std::exp(-local) * residual;
    }
    return half * result * half.adjoint();
}
void path_tests() {
    const auto h = spin_hamiltonian(0.31, 0.73), w = spin_coupling(), rho = coherent();
    const double dt = 0.13, g = 0.47, omega = 1.7;
    for (std::size_t radius : {0, 1, 2, 3, 8})
        for (std::size_t memory : {0, 1, 3, 5})
            for (bool prebuild : {false, true}) {
                HybridSettings s;
                s.dt = dt;
                s.local_radius = radius;
                s.memory_steps = memory;
                s.prebuild_window = prebuild;
                s.influence_panels = 64;
                s.residual_rule = HybridSettings::ResidualRule::global;
                HybridSolver solver(
                    h, w, rho, [=](double t) { return g * g * std::exp(-I * omega * t); }, s,
                    test_threads(2));
                for (std::size_t n = 1; n <= 4; ++n) {
                    solver.step();
                    close(solver.density(), paths(h, rho, {1, -1}, dt, n, radius, memory, g, omega),
                          2e-12, "Independent path/Wick sum");
                    close(solver.density(), solver.density().adjoint(), 2e-13,
                          "Hybrid Hermiticity");
                    require(std::abs(solver.density().trace() - Complex(1)) < 2e-13,
                            "Hybrid trace");
                }
            }
    // Five cells allow two disjoint far bonds and a quadratic residual word.
    HybridSettings s;
    s.dt = dt;
    s.local_radius = 1;
    s.influence_panels = 64;
    s.residual_rule = HybridSettings::ResidualRule::global;
    HybridSolver solver(h, w, rho, [=](double t) { return g * g * std::exp(-I * omega * t); }, s);
    for (int j = 0; j < 5; ++j)
        solver.step();
    close(solver.density(), paths(h, rho, {1, -1}, dt, 5, 1, 0, g, omega), 3e-12,
          "Five-cell mixed diagrams");
    for (std::size_t radius : {0, 1})
        for (std::size_t cap : {1, 2}) {
            s.local_radius = radius;
            s.max_open = cap;
            s.memory_steps = 3;
            HybridSolver capped(
                h, w, rho, [=](double t) { return g * g * std::exp(-I * omega * t); }, s);
            for (int j = 0; j < 5; ++j)
                capped.step();
            close(capped.density(), paths(h, rho, {1, -1}, dt, 5, radius, 3, g, omega, false, cap),
                  3e-12, "Capped diagrams with transient D+1");
        }
    Matrix asymmetric(2);
    asymmetric(0, 0) = 0.2;
    asymmetric(1, 1) = 1.1;
    s.max_open = 0;
    s.local_radius = 1;
    s.memory_steps = 0;
    HybridSolver asym(
        h, asymmetric, rho, [=](double t) { return g * g * std::exp(-I * omega * t); }, s);
    for (int j = 0; j < 4; ++j)
        asym.step();
    close(asym.density(), paths(h, rho, {0.2, 1.1}, dt, 4, 1, 0, g, omega), 3e-12,
          "Imaginary self influence with asymmetric eigenvalues");
    std::cout
        << "PASS: independent path/Wick sums, r=0/1/2/3/8, finite/full memory, growing/prebuilt, trace/Hermiticity\n";
}
void free_and_basis_tests() {
    const auto hs = spin_hamiltonian(0.3, 0.9), rho = coherent();
    for (std::size_t radius : {0, 1, 2, 7}) {
        HybridSettings s;
        s.dt = 0.04;
        s.local_radius = radius;
        s.memory_steps = 4;
        s.max_open = 2;
        HybridSolver solver(hs, spin_coupling(), rho, [](double) { return Complex(0); }, s);
        for (int j = 0; j < 8; ++j)
            solver.step();
        const auto u = expm((-I * 0.32) * hs);
        close(solver.density(), u * rho * u.adjoint(), 2e-13, "Zero bath exact system evolution");
    }
    // A known complex change of basis verifies eigenvector phases and export.
    Matrix generator(3);
    generator(0, 1) = Complex(0.2, 0.4);
    generator(1, 0) = std::conj(generator(0, 1));
    generator(1, 2) = Complex(-0.3, 0.15);
    generator(2, 1) = std::conj(generator(1, 2));
    const auto rotation = expm(I * generator), adjoint = rotation.adjoint();
    Matrix w(3);
    w(0, 0) = -0.7;
    w(1, 1) = 0.2;
    w(2, 2) = 1.1;
    const auto h = chain_hamiltonian(3, 0.6), r = localized_density(3);
    HybridSettings s;
    s.dt = 0.08;
    s.local_radius = 2;
    s.memory_steps = 4;
    auto bath = [](double t) { return 0.12 * std::exp(-I * 1.3 * t); };
    HybridSolver a(h, w, r, bath, s),
        b(rotation * h * adjoint, rotation * w * adjoint, rotation * r * adjoint, bath, s);
    for (int j = 0; j < 5; ++j) {
        a.step();
        b.step();
        close(b.density(), rotation * a.density() * adjoint, 3e-12, "Complex coupling eigenbasis");
    }
    std::cout << "PASS: zero bath and complex 3-level coupling basis covariance\n";
}
void parallel_and_limits() {
    HybridSettings s;
    s.dt = 0.07;
    s.memory_steps = 6;
    s.local_radius = 2;
    s.max_open = 3;
    const auto h = spin_hamiltonian(0.2, 0.8), w = spin_coupling(), r = coherent();
    auto bath = [](double t) { return 0.2 * std::exp(-I * 1.1 * t); };
    HybridSolver serial(h, w, r, bath, s, 1);
#ifdef _OPENMP
    HybridSolver parallel(h, w, r, bath, s, 10);
#else
    HybridSolver parallel(h, w, r, bath, s, 1);
#endif
    for (int j = 0; j < 9; ++j) {
        serial.step();
        parallel.step();
        for (unsigned q = 0; q < 2; ++q)
            require(serial.auxiliary_values(q) == parallel.auxiliary_values(q),
                    "Bitwise parallel auxiliaries");
    }
    for (unsigned test = 0; test < 5; ++test) {
        auto bad = s;
        if (test == 0)
            bad.max_states = 1;
        if (test == 1)
            bad.max_values = 16;
        if (test == 2)
            bad.influence_panels = 3;
        if (test == 3)
            bad.dt = 0;
        if (test == 4)
            bad.local_radius = std::numeric_limits<std::size_t>::max();
        bool threw = false;
        try {
            HybridSolver limited(h, w, r, bath, bad);
            for (int j = 0; j < 4; ++j)
                limited.step();
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "Invalid settings/resource bounds must fail");
    }
    // Full-history growth and long keys with a small cap, beyond packed-key lengths.
    s.memory_steps = 81;
    s.local_radius = 1;
    s.max_open = 1;
    HybridSolver long_window(h, w, r, bath, s);
    for (int j = 0; j < 3; ++j)
        long_window.step();
    require(finite(long_window.density()), "81-slot hybrid history");
    std::cout
        << "PASS: bitwise 1/10-worker auxiliary agreement (OpenMP builds), allocation limits, 81-slot history\n";
}
void buffer_and_tile_tests() {
    // Cover tile tails (9/81 histories), the four-way kernel, r=0, full-local
    // swaps, and resizing both the local history and residual state stores.
    struct Case {
        std::size_t dimension, radius, memory, steps;
    };
    for (const auto c : {Case{1, 0, 3, 5}, Case{2, 0, 3, 5}, Case{2, 4, 6, 8}, Case{2, 4, 0, 7},
                         Case{2, 4, 5, 7}, Case{3, 1, 3, 5}, Case{3, 2, 4, 6}, Case{3, 2, 3, 5}}) {
        auto h = c.dimension == 1 ? Matrix(1) : chain_hamiltonian(c.dimension, 0.6);
        Matrix w(c.dimension);
        for (std::size_t j = 0; j < c.dimension; ++j)
            w(j, j) = 0.2 + 0.3 * j;
        HybridSettings s;
        s.dt = .07;
        s.local_radius = c.radius;
        s.memory_steps = c.memory;
        s.max_open = 2;
        auto bath = [](double t) { return .2 * std::exp(-I * 1.1 * t); };
        HybridSolver serial(h, w, localized_density(c.dimension), bath, s, 1);
        HybridSolver parallel(h, w, localized_density(c.dimension), bath, s, test_threads(10));
        s.prebuild_window = false;
        HybridSolver growing(h, w, localized_density(c.dimension), bath, s, test_threads(2));
        for (std::size_t step = 0; step < c.steps; ++step) {
            serial.step();
            parallel.step();
            growing.step();
            close(serial.density(), growing.density(), 2e-13, "Growing/prebuilt buffer reuse");
            for (unsigned q = 0; q < 2; ++q) {
                const auto &values = serial.auxiliary_values(q);
                require(values == parallel.auxiliary_values(q), "Tiled gather thread determinism");
                const auto rows = serial.state_count(q);
                std::size_t active = 0;
                if (rows) {
                    const auto width = values.size() / rows;
                    for (std::size_t row = 0; row < rows; ++row) {
                        bool nonzero = false;
                        for (std::size_t j = 0; j < width; ++j)
                            nonzero |= values[row * width + j] != Complex(0);
                        active += nonzero;
                    }
                }
                require(active == serial.nonzero_state_count(q) &&
                            active == parallel.nonzero_state_count(q),
                        "Nonzero counts after buffer reuse");
            }
        }
    }
    std::cout
        << "PASS: tiled gather tails, sequential scratch reuse, full-local swaps, growing windows and counts\n";
}
Matrix kron(const Matrix &a, const Matrix &b) {
    Matrix c(a.n * b.n);
    for (std::size_t i = 0; i < a.n; ++i)
        for (std::size_t j = 0; j < a.n; ++j)
            for (std::size_t k = 0; k < b.n; ++k)
                for (std::size_t l = 0; l < b.n; ++l)
                    c(i * b.n + k, j * b.n + l) = a(i, j) * b(k, l);
    return c;
}
Matrix oscillator_exact(double time, double g, double omega, std::size_t nb) {
    const auto hs = spin_hamiltonian(0.3, 0.8), ws = spin_coupling(), rho = coherent();
    Matrix hb(nb), wb(nb), vacuum(nb);
    vacuum(0, 0) = 1;
    for (std::size_t j = 0; j < nb; ++j) {
        hb(j, j) = omega * j;
        if (j + 1 < nb)
            wb(j, j + 1) = wb(j + 1, j) = g * std::sqrt(j + 1.0);
    }
    const auto total =
        kron(hs, Matrix::identity(nb)) + kron(Matrix::identity(2), hb) + kron(ws, wb);
    const auto u = expm((-I * time) * total), state = u * kron(rho, vacuum) * u.adjoint();
    Matrix result(2);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            for (std::size_t k = 0; k < nb; ++k)
                result(i, j) += state(i * nb + k, j * nb + k);
    return result;
}
void convergence() {
    const double time = 0.4, g = 0.25, omega = 1.3;
    const auto exact = oscillator_exact(time, g, omega, 8);
    close(exact, oscillator_exact(time, g, omega, 10), 2e-14, "Oscillator dimension convergence");
    auto bath = [=](double t) { return g * g * std::exp(-I * omega * t); };
    for (std::size_t radius : {0, 1, 2}) {
        double errors[3];
        unsigned at = 0;
        for (int n : {4, 8, 16}) {
            HybridSettings s;
            s.dt = time / n;
            s.local_radius = radius;
            s.max_open = 4;
            HybridSolver solver(spin_hamiltonian(0.3, 0.8), spin_coupling(), coherent(), bath, s,
                                test_threads(4));
            for (int j = 0; j < n; ++j)
                solver.step();
            errors[at++] = (solver.density() - exact).norm();
            std::cout << std::setprecision(12) << "oscillator r=" << radius << " N=" << n
                      << " error=" << errors[at - 1] << '\n';
        }
        const double p1 = std::log2(errors[0] / errors[1]), p2 = std::log2(errors[1] / errors[2]);
        std::cout << "orders=" << p1 << "," << p2 << '\n';
        require(p1 > 1.7 && p2 > 1.7 && p1 < 2.4 && p2 < 2.4, "Second-order hybrid convergence");
    }
    // Pure dephasing: compare to the continuous Gaussian integral with no system-path sum.
    const auto rho = coherent();
    Matrix exact_dephasing = rho;
    exact_dephasing(0, 1) *= std::exp(-2.0 * I * 0.3 * time) *
                             std::exp(-4 * g * g * (1 - std::cos(omega * time)) / (omega * omega));
    exact_dephasing(1, 0) = std::conj(exact_dephasing(0, 1));
    HybridSettings s;
    s.dt = time / 6;
    s.local_radius = 5;
    s.memory_steps = 6;
    s.influence_panels = 64;
    HybridSolver local(spin_hamiltonian(0.3, 0), spin_coupling(), rho, bath, s);
    for (int j = 0; j < 6; ++j)
        local.step();
    close(local.density(), exact_dephasing, 2e-13, "Fully local pure dephasing");
    // Exercise an arbitrary larger radius after its history has saturated.
    s.local_radius = 8;
    s.memory_steps = 9;
    s.dt = 0.04;
    HybridSolver radius8(spin_hamiltonian(0.3, 0), spin_coupling(), rho, bath, s, test_threads(4));
    for (int j = 0; j < 10; ++j)
        radius8.step();
    Complex exponent = 10.0 * oscillator_eta(0, s.dt, g, omega);
    for (std::size_t lag = 1; lag < 9; ++lag)
        exponent += double(10 - lag) * oscillator_eta(lag, s.dt, g, omega);
    Matrix finite_memory = rho;
    finite_memory(0, 1) *= std::exp(-4 * exponent.real()) * std::exp(-2.0 * I * 0.3 * 0.4);
    finite_memory(1, 0) = std::conj(finite_memory(0, 1));
    close(radius8.density(), finite_memory, 3e-13, "r=8 saturated-history finite-memory QuAPI");
    // Establish cap error separately, at the finest time grid used above.
    s.dt = time / 16;
    s.local_radius = 1;
    s.memory_steps = 0;
    s.max_open = 3;
    HybridSolver cap3(spin_hamiltonian(0.3, 0.8), spin_coupling(), rho, bath, s, test_threads(4));
    s.max_open = 4;
    HybridSolver cap4(spin_hamiltonian(0.3, 0.8), spin_coupling(), rho, bath, s, test_threads(4));
    for (int j = 0; j < 16; ++j) {
        cap3.step();
        cap4.step();
    }
    const double cap_error = (cap3.density() - cap4.density()).norm();
    std::cout << "cap3_vs_cap4=" << cap_error << '\n';
    require(cap_error < 2e-10, "Vertex cutoff convergence independent of dt");
    s.max_open = 5;
    HybridSolver cap5(spin_hamiltonian(0.3, 0.8), spin_coupling(), rho, bath, s, test_threads(4));
    for (int j = 0; j < 16; ++j)
        cap5.step();
    const double finer_cap_error = (cap4.density() - cap5.density()).norm();
    std::cout << "cap4_vs_cap5=" << finer_cap_error << '\n';
    require(finer_cap_error < 1e-12, "Cap4 accuracy at finest grid");
    std::cout
        << "PASS: oscillator time convergence, fully local exact dephasing, separate cap check\n";
}
} // namespace
int main(int argc, char **) {
    try {
        path_tests();
        free_and_basis_tests();
        parallel_and_limits();
        buffer_and_tile_tests();
        if (argc == 1)
            convergence();
        std::cout << "All hybrid tests passed.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "HYBRID FAILURE: " << e.what() << '\n';
        return 1;
    }
}
