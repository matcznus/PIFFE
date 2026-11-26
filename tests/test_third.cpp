#include "dyson.hpp"
#include <iomanip>
#include <iostream>

using namespace dyson;
class ThirdSolver : public dyson::Solver {
  public:
    ThirdSolver(Matrix h, Matrix w, Matrix r, std::function<Complex(double)> c,
                SolverSettings s = {}, bool pre = true)
        : dyson::Solver(h, w, r, c, s, 3, 1, pre) {}
};
namespace {
void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}
void close(const Matrix &a, const Matrix &b, double tolerance, const std::string &message) {
    const double error = (a - b).norm();
    if (error > tolerance)
        throw std::runtime_error(message + ": error=" + std::to_string(error));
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
Matrix partial_trace(const Matrix &a, std::size_t bath_dimension) {
    Matrix r(a.n / bath_dimension);
    for (std::size_t i = 0; i < r.n; ++i)
        for (std::size_t j = 0; j < r.n; ++j)
            for (std::size_t k = 0; k < bath_dimension; ++k)
                r(i, j) += a(i * bath_dimension + k, j * bath_dimension + k);
    return r;
}
void matrix_and_free_test() {
    const auto hs = spin_hamiltonian(0.3, 0.7);
    const double t = 0.43, r = std::hypot(0.3, 0.7);
    const Matrix exact = std::cos(r * t) * Matrix::identity(2) + (-I * std::sin(r * t) / r) * hs;
    close(expm((-I * t) * hs), exact, 2e-14, "Matrix exponential vs Pauli formula");
    SolverSettings s;
    s.dt = t / 7;
    auto rho = localized_density(2);
    ThirdSolver solver(hs, spin_coupling(), rho, [](double) { return Complex(0.0); }, s);
    for (int j = 0; j < 7; ++j)
        solver.step();
    close(solver.density(), exact * rho * exact.adjoint(), 2e-13, "Uncoupled exact propagation");
    require(solver.state_count(0) == 1 && solver.state_count(1) == 0 && solver.state_count(2) == 0,
            "Zero bath should not allocate open states");
    std::cout << "PASS: matrix exponential and zero-bath free evolution\n";
}
void bath_test() {
    OhmicSettings s;
    s.modes = 31;
    s.omega_max = 9.0;
    OhmicBath bath(s);
    const double t = 0.37;
    Complex reference = 0.0;
    const double f = 1.0 - std::exp(-s.omega_max / s.omega_c);
    for (std::size_t j = 1; j <= s.modes; ++j) {
        const double w = -s.omega_c * std::log(1.0 - static_cast<double>(j) * f / s.modes);
        const double c = w * std::sqrt(s.xi * s.omega_c * f / s.modes);
        reference += c * c / (2 * w) *
                     Complex(std::cos(w * t) / std::tanh(s.beta * w / 2), -std::sin(w * t));
    }
    require(std::abs(bath(t) - reference) < 2e-14, "Paper bath normalization");
    require(std::abs(bath(-t) - std::conj(bath(t))) < 1e-15, "Bath conjugate symmetry");
    s.continuum = true;
    s.beta = std::numeric_limits<double>::infinity();
    s.omega_max = 40 * s.omega_c;
    s.quadrature_panels = 16384;
    const OhmicBath continuous(s);
    for (double tau : {0.0, 0.2, 0.7}) {
        const Complex analytic = 0.5 * s.xi / std::pow(Complex(1.0 / s.omega_c, tau), 2);
        require(std::abs(continuous(tau) - analytic) < 2e-11,
                "Continuum bath vs zero-temperature analytic integral");
    }
    s.beta = 0.2;
    require(std::isfinite(OhmicBath(s)(0.0).real()), "Continuum omega=0 thermal limit");
    std::cout << "PASS: discrete bath, conjugation, continuum analytic limit, thermal endpoint\n";
}
// Independent reference: explicitly propagate a system plus one oscillator.
// No Wick recursion and no auxiliary configurations are used in this reference.
void explicit_bath_test() {
    const std::size_t nb = 8;
    const double omega = 1.3, g = 0.37, dt = 0.09;
    Matrix hs = spin_hamiltonian(0.4, 0.25), ws(2), rho(2);
    ws(0, 0) = 0.2;
    ws(1, 1) = -0.1;
    ws(0, 1) = Complex(0.17, 0.35);
    ws(1, 0) = std::conj(ws(0, 1));
    rho(0, 0) = 0.7;
    rho(1, 1) = 0.3;
    rho(0, 1) = Complex(0.06, 0.12);
    rho(1, 0) = std::conj(rho(0, 1));
    Matrix hb(nb), wb(nb), vacuum(nb);
    vacuum(0, 0) = 1.0;
    for (std::size_t j = 0; j < nb; ++j) {
        hb(j, j) = omega * j;
        if (j + 1 < nb)
            wb(j, j + 1) = wb(j + 1, j) = g * std::sqrt(j + 1.0);
    }
    const Matrix h0 = kron(hs, Matrix::identity(nb)) + kron(Matrix::identity(2), hb);
    const Matrix w = kron(ws, wb), u = expm((-I * dt / 2.0) * h0);
    auto free = [&](const Matrix &d) { return u * d * u.adjoint(); };
    auto b = [&](const Matrix &d) { return (-I) * (w * d - d * w); };
    Matrix y0 = kron(rho, vacuum), y1(y0.n), y2(y0.n);
    const Matrix uq = expm((-I * dt / 4.0) * h0);
    auto fq = [&](const Matrix &d) { return uq * d * uq.adjoint(); };
    auto p = [&](const Matrix &d) {
        const auto f = free(d);
        return free(f + dt * b(f));
    };
    auto q = [&](const Matrix &d) { return (dt * dt / 2.0) * free(b(b(free(d)))); };
    auto r = [&](const Matrix &d) {
        return (2 * dt / 3.0) *
                   (fq(fq(fq(b(fq(d))))) - 2.0 * free(b(free(d))) + fq(b(fq(fq(fq(d)))))) +
               (dt * dt / 3.0) * (fq(b(free(b(fq(d))))) - free(b(b(free(d))))) +
               (dt * dt * dt / 6.0) * free(b(b(b(free(d)))));
    };
    SolverSettings s;
    s.dt = dt;
    ThirdSolver solver(
        hs, ws, rho, [=](double tau) { return g * g * std::exp(-I * omega * tau); }, s);
    for (int step = 0; step < 4; ++step) {
        const auto n2 = p(y2) + q(y1) + r(y0), n1 = p(y1) + q(y0), n0 = p(y0);
        y0 = n0;
        y1 = n1;
        y2 = n2;
        solver.step();
        close(solver.density(), partial_trace(y0 + y1 + y2, nb), 3e-13,
              "Wick solver vs explicit oscillator, step " + std::to_string(step + 1));
        require(std::abs(solver.density().trace() - Complex(1.0)) < 3e-13, "Trace preservation");
        close(solver.density(), solver.density().adjoint(), 3e-13, "Hermiticity preservation");
    }
    std::cout << "PASS: four steps vs explicit oscillator with complex noncommuting H_s,W_s\n";
}
void cutoffs_test() {
    const auto hs = spin_hamiltonian(0.3, 0.8), ws = spin_coupling(), rho = localized_density(2);
    OhmicSettings bs;
    bs.modes = 40;
    OhmicBath bath(bs);
    SolverSettings s;
    s.dt = 0.13;
    s.memory_steps = 3;
    ThirdSolver windowed(hs, ws, rho, [&](double t) { return bath(t); }, s);
    ThirdSolver growing(hs, ws, rho, [&](double t) { return bath(t); }, s, false);
    s.memory_steps = 0;
    ThirdSolver full(
        hs, ws, rho, [&](double t) { return std::abs(t) > 2.001 * s.dt ? Complex(0.0) : bath(t); },
        s);
    for (int j = 0; j < 6; ++j) {
        windowed.step();
        full.step();
        growing.step();
        close(windowed.density(), growing.density(), 3e-13, "Prebuilt vs growing window");
        close(windowed.density(), full.density(), 3e-13,
              "Memory cutoff vs explicit zero correlation");
    }
    ThirdSolver uncut(hs, ws, rho, [&](double t) { return bath(t); }, s);
    s.max_open = 1;
    ThirdSolver cut(hs, ws, rho, [&](double t) { return bath(t); }, s);
    uncut.step();
    cut.step();
    close(uncut.density(), cut.density(), 1e-14,
          "Within-Q transient open vertex must not be dropped");
    s.max_open = 0;
    s.max_states = 1;
    ThirdSolver limited(hs, ws, rho, [&](double t) { return bath(t); }, s);
    bool threw = false;
    try {
        limited.step();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "Resource limit must fail rather than silently truncate");
    std::cout << "PASS: memory truncation, intra-correction cutoff handling, resource limit\n";
}
void convergence_test() {
    const std::size_t nb = 12;
    const double omega = 1.3, g = 0.6, T = 0.2;
    const auto hs = spin_hamiltonian(.4, .7), ws = spin_coupling(), rho = localized_density(2);
    Matrix hb(nb), wb(nb), vac(nb);
    vac(0, 0) = 1;
    for (std::size_t j = 0; j < nb; ++j) {
        hb(j, j) = omega * j;
        if (j + 1 < nb)
            wb(j, j + 1) = wb(j + 1, j) = g * std::sqrt(j + 1.0);
    }
    const auto H = kron(hs, Matrix::identity(nb)) + kron(Matrix::identity(2), hb) + kron(ws, wb);
    const auto u = expm((-I * T) * H), exact = partial_trace(u * kron(rho, vac) * u.adjoint(), nb);
    double errors[3];
    unsigned at = 0;
    std::cout << "Noncommuting oscillator convergence vs full Hamiltonian exponential (T=0.2):\n";
    for (int n : {4, 8, 16}) {
        SolverSettings s;
        s.dt = T / n;
        s.max_open = 4;
        ThirdSolver solver(
            hs, ws, rho, [=](double t) { return g * g * std::exp(-I * omega * t); }, s);
        for (int j = 0; j < n; ++j)
            solver.step();
        errors[at++] = (solver.density() - exact).norm();
        std::cout << std::setprecision(12) << "  N=" << n << " h=" << s.dt
                  << " error=" << errors[at - 1] << '\n';
    }
    const double p1 = std::log2(errors[0] / errors[1]), p2 = std::log2(errors[1] / errors[2]);
    std::cout << "  observed orders=" << p1 << ", " << p2 << '\n';
    require(p1 > 2.8 && p1 < 3.2 && p2 > 2.8 && p2 < 3.2, "Expected third-order convergence");
    // Independently bound the open-vertex truncation at the middle grid.
    SolverSettings s;
    s.dt = T / 8;
    s.max_open = 4;
    auto c = [=](double t) { return g * g * std::exp(-I * omega * t); };
    ThirdSolver capped(hs, ws, rho, c, s);
    s.max_open = 6;
    ThirdSolver expanded(hs, ws, rho, c, s);
    for (int j = 0; j < 8; ++j) {
        capped.step();
        expanded.step();
    }
    const double cutoff = (capped.density() - expanded.density()).norm();
    std::cout << "  max_open 4 versus 6 at N=8: " << cutoff << '\n';
    require(cutoff < errors[1] * 0.001, "Vertex cutoff must not dominate convergence measurement");
}

} // namespace
int main() {
    try {
        matrix_and_free_test();
        bath_test();
        explicit_bath_test();
        cutoffs_test();
        convergence_test();
        std::cout << "All tests passed.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "TEST FAILURE: " << e.what() << '\n';
        return 1;
    }
}
