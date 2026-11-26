#include "dyson.hpp"
#include "hybrid.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unordered_set>

using namespace dyson;
namespace {
const char *help = R"(dyson: optimized second-/third-order discrete Dyson solver

Build: make
Run:   ./dyson --dt 0.1 --steps 8 --output spin.csv

Physical parameters:
  --model spin|chain       Default spin: H_s=epsilon*sigma_z+delta*sigma_x,
                          W_s=sigma_z. Chain uses nearest-neighbor hopping.
  --epsilon REAL          Spin bias (default 0)
  --delta REAL            Spin tunneling (default 1)
  --levels INTEGER        Chain dimension (default 11)
  --omega REAL            Chain hopping (default 1)
  --initial site|plus|ends Initial state: first site (default), spin |+>, or
                          equal incoherent mixture of first and last sites
  --xi REAL               Kondo parameter (default 0.2)
  --beta REAL|inf         Inverse temperature (default 5)
  --omega-c REAL          Ohmic cutoff scale (default 2.5)
  --omega-max REAL        Bath upper frequency (default 10*omega-c)
  --bath discrete|continuum  Paper (7.3)-(7.4), or continuum integral
  --modes INTEGER         Discrete bath oscillators (default 400)
  --quadrature-panels INTEGER  Even continuum quadrature count (default 4096)

Numerical parameters:
  --method dyson|hybrid   Existing Dyson (default), or local QuAPI/residual hybrid
  --order 2|3             Temporal order (default 2); hybrid supports 2 only
  --local-radius INTEGER Hybrid resums influence lags 0,...,r (default 1)
  --residual-rule manuscript|global|current-degrees  Hybrid rule (default manuscript)
  --max-degree INTEGER   Hybrid manuscript D_max, including literal zero
                         Alternative to --max-open
  --max-values INTEGER   Hybrid complex scalars per array (default 16000000)
  --influence-panels INTEGER  Hybrid even Simpson panels per half-interval (default 32)
  --threads INTEGER       OpenMP threads (default 1); 0 uses OMP_NUM_THREADS
  --grow-window           Build gradually instead of prebuilding fixed memory
  --dt REAL               Time step (default 0.1)
  --steps INTEGER         Number of steps (default 8)
  --memory-steps INTEGER  0=no cutoff (default); K retains lags 0,...,K-1
  --max-open INTEGER      0=no cutoff (default); otherwise maximum open vertices
  --max-states INTEGER    Fail above this many states in any store (default 1000000)
  --output PATH           Density and population CSV (default trajectory.csv)
  --correlation-output PATH  Optional cached-lag correlation CSV
  --quiet                 Suppress per-step progress
  --help                  Show this help

The memory and degree cutoffs are independent approximations. Hybrid defaults
to the manuscript's two-stage Expanded QuAPI recurrence. The Dyson method
uses the separate globally truncated Liouville scheme. See README.md.
)";
std::size_t integer(const std::string &s) {
    if (s.empty() || s.front() == '-')
        throw std::invalid_argument("Expected nonnegative integer: " + s);
    std::size_t end = 0;
    auto value = std::stoull(s, &end);
    if (end != s.size() || value > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("Invalid integer: " + s);
    return static_cast<std::size_t>(value);
}
double real(const std::string &s) {
    std::size_t end = 0;
    double value = std::stod(s, &end);
    if (end != s.size() || std::isnan(value))
        throw std::invalid_argument("Invalid real number: " + s);
    return value;
}
} // namespace
// Parse the physical and numerical settings, then write densities and
// diagnostics without renormalization, positivity repair, or thresholding.
int main(int argc, char **argv) {
    try {
        OhmicSettings bs;
        SolverSettings ss;
        HybridSettings hybrid_settings;
        std::string method = "dyson", residual_rule = "manuscript";
        std::size_t steps = 8, levels = 11;
        double epsilon = 0.0, delta = 1.0, omega = 1.0;
        std::string model = "spin", initial = "site", output = "trajectory.csv", correlation_output;
        bool quiet = false, omega_max_set = false, prebuild = true;
        int threads = 1;
        unsigned order = 2;
        std::unordered_set<std::string> seen;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--help") {
                std::cout << help;
                return 0;
            }
            if (key == "--grow-window") {
                prebuild = false;
                continue;
            }
            if (key == "--quiet") {
                quiet = true;
                continue;
            }
            if (!seen.insert(key).second)
                throw std::invalid_argument("Repeated option: " + key);
            if (i + 1 == argc)
                throw std::invalid_argument("Missing value for " + key);
            const std::string value = argv[++i];
            if (key == "--model")
                model = value;
            else if (key == "--method")
                method = value;
            else if (key == "--max-degree")
                hybrid_settings.max_degree = integer(value);
            else if (key == "--residual-rule") {
                residual_rule = value;
                if (value == "manuscript")
                    hybrid_settings.residual_rule = HybridSettings::ResidualRule::manuscript;
                else if (value == "global")
                    hybrid_settings.residual_rule = HybridSettings::ResidualRule::global;
                else if (value == "current-degrees")
                    hybrid_settings.residual_rule = HybridSettings::ResidualRule::current_degrees;
                else
                    throw std::invalid_argument("Unknown hybrid residual rule: " + value);
            } else if (key == "--local-radius")
                hybrid_settings.local_radius = integer(value);
            else if (key == "--max-values")
                hybrid_settings.max_values = integer(value);
            else if (key == "--influence-panels") {
                const auto n = integer(value);
                if (n > std::numeric_limits<unsigned>::max())
                    throw std::invalid_argument("Influence panel count too large");
                hybrid_settings.influence_panels = static_cast<unsigned>(n);
            } else if (key == "--order") {
                const auto n = integer(value);
                if (n != 2 && n != 3)
                    throw std::invalid_argument("order must be 2 or 3");
                order = static_cast<unsigned>(n);
            } else if (key == "--threads") {
                const auto n = integer(value);
                if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                    throw std::invalid_argument("Thread count too large");
                threads = static_cast<int>(n);
            } else if (key == "--initial")
                initial = value;
            else if (key == "--epsilon")
                epsilon = real(value);
            else if (key == "--delta")
                delta = real(value);
            else if (key == "--omega")
                omega = real(value);
            else if (key == "--levels")
                levels = integer(value);
            else if (key == "--xi")
                bs.xi = real(value);
            else if (key == "--beta")
                bs.beta = real(value);
            else if (key == "--omega-c")
                bs.omega_c = real(value);
            else if (key == "--omega-max") {
                bs.omega_max = real(value);
                omega_max_set = true;
            } else if (key == "--bath") {
                if (value != "discrete" && value != "continuum")
                    throw std::invalid_argument("Unknown bath: " + value);
                bs.continuum = value == "continuum";
            } else if (key == "--modes")
                bs.modes = integer(value);
            else if (key == "--quadrature-panels")
                bs.quadrature_panels = integer(value);
            else if (key == "--dt")
                ss.dt = real(value);
            else if (key == "--steps")
                steps = integer(value);
            else if (key == "--memory-steps")
                ss.memory_steps = integer(value);
            else if (key == "--max-open")
                ss.max_open = integer(value);
            else if (key == "--max-states")
                ss.max_states = integer(value);
            else if (key == "--output")
                output = value;
            else if (key == "--correlation-output")
                correlation_output = value;
            else
                throw std::invalid_argument("Unknown option: " + key);
        }
        if (method != "dyson" && method != "hybrid")
            throw std::invalid_argument("Unknown method: " + method);
        if (method == "hybrid" && order != 2)
            throw std::invalid_argument("Hybrid currently supports order 2 only");
        if (method != "hybrid" && (seen.count("--local-radius") || seen.count("--max-values") ||
                                   seen.count("--influence-panels") ||
                                   seen.count("--residual-rule") || seen.count("--max-degree")))
            throw std::invalid_argument("Hybrid options require --method hybrid");
        if (seen.count("--max-degree") && seen.count("--max-open"))
            throw std::invalid_argument("Choose either --max-degree or --max-open");
        if (!omega_max_set)
            bs.omega_max = 10.0 * bs.omega_c;
        if (model != "spin" && model != "chain")
            throw std::invalid_argument("Unknown model: " + model);
        if (model == "spin")
            levels = 2;
        if (levels < 2 || levels > 10000)
            throw std::invalid_argument("Invalid system dimension");
        if (steps == 0 || !std::isfinite(ss.dt * static_cast<double>(steps)))
            throw std::invalid_argument("Steps must be positive and final time finite");
        if (!correlation_output.empty() && correlation_output == output)
            throw std::invalid_argument("Trajectory and correlation output paths must differ");
        Matrix hs =
            model == "spin" ? spin_hamiltonian(epsilon, delta) : chain_hamiltonian(levels, omega);
        Matrix ws = model == "spin" ? spin_coupling() : chain_coupling(levels);
        Matrix rho = localized_density(levels);
        if (initial == "plus") {
            if (levels != 2)
                throw std::invalid_argument("plus initial state requires two levels");
            for (auto &z : rho.data)
                z = 0.5;
        } else if (initial == "ends") {
            rho(0, 0) = rho(levels - 1, levels - 1) = 0.5;
        } else if (initial != "site")
            throw std::invalid_argument("Unknown initial state: " + initial);
        const OhmicBath bath(bs);
        auto run = [&](auto &solver) {
            auto active = [&](unsigned q) { return q < order ? solver.nonzero_state_count(q) : 0; };
            auto allocated = [&](unsigned q) { return q < order ? solver.state_count(q) : 0; };
            std::ofstream out(output);
            if (!out)
                throw std::runtime_error("Cannot open output: " + output);
            out << std::setprecision(17) << "time";
            for (std::size_t j = 0; j < levels; ++j)
                out << ",population_" << j;
            out << ",sigma_z,trace_re,trace_im,hermiticity_error,states_q0,states_q1,states_q2,matrix_bytes,topology_bytes,buffer_bytes,step_seconds,allocated_q0,allocated_q1,allocated_q2,initialization_seconds,order,method,local_radius,residual_rule,max_degree";
            for (std::size_t i = 0; i < levels; ++i)
                for (std::size_t j = 0; j < levels; ++j)
                    out << ",rho_" << i << '_' << j << "_re,rho_" << i << '_' << j << "_im";
            out << '\n';
            auto write = [&](double seconds) {
                const Matrix r = solver.density();
                if (!finite(r))
                    throw std::runtime_error(
                        "Nonfinite density matrix; reduce dt/check convergence");
                out << solver.time();
                for (std::size_t j = 0; j < levels; ++j)
                    out << ',' << r(j, j).real();
                out << ','
                    << (levels == 2 ? r(0, 0).real() - r(1, 1).real()
                                    : std::numeric_limits<double>::quiet_NaN())
                    << ',' << r.trace().real() << ',' << r.trace().imag() << ','
                    << (r - r.adjoint()).norm() << ',' << active(0) << ',' << active(1) << ','
                    << active(2) << ',' << solver.matrix_bytes() << ',' << solver.topology_bytes()
                    << ',' << solver.buffer_bytes() << ',' << seconds << ',' << allocated(0) << ','
                    << allocated(1) << ',' << allocated(2) << ',' << solver.initialization_seconds()
                    << ',' << order << ',' << method << ','
                    << (method == "hybrid" ? hybrid_settings.local_radius : 0) << ','
                    << (method == "hybrid" ? residual_rule : "none") << ',';
                if (method == "hybrid" && hybrid_settings.max_degree)
                    out << *hybrid_settings.max_degree;
                else if (ss.max_open)
                    out << ss.max_open;
                else
                    out << "unlimited";
                for (auto z : r.data)
                    out << ',' << z.real() << ',' << z.imag();
                out << '\n';
            };
            std::cerr << "method=" << method
                      << " local_radius=" << (method == "hybrid" ? hybrid_settings.local_radius : 0)
                      << " order=" << order << " threads=" << solver.threads()
                      << " prebuild=" << prebuild << " model=" << model << " d=" << levels
                      << " dt=" << ss.dt << " steps=" << steps << " xi=" << bs.xi
                      << " beta=" << bs.beta << " omega_c=" << bs.omega_c
                      << " omega_max=" << bs.omega_max
                      << " bath=" << (bs.continuum ? "continuum" : "discrete")
                      << " modes=" << bs.modes << " memory_steps=" << ss.memory_steps
                      << " max_open=" << ss.max_open
                      << " residual_rule=" << (method == "hybrid" ? residual_rule : "none");
            if (method == "hybrid" && hybrid_settings.max_degree)
                std::cerr << " max_degree=" << *hybrid_settings.max_degree;
            std::cerr << '\n';
            write(0.0);
            for (std::size_t n = 0; n < steps; ++n) {
                const double setup_before = solver.initialization_seconds();
                const auto start = std::chrono::steady_clock::now();
                solver.step();
                const double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                write(seconds);
                if (!quiet)
                    std::cerr << "step " << n + 1 << " t=" << solver.time()
                              << " nonzero_states=" << active(0) << '+' << active(1) << '+'
                              << active(2) << " allocated=" << allocated(0) << '+' << allocated(1)
                              << '+' << allocated(2) << " initialization_seconds="
                              << solver.initialization_seconds() - setup_before
                              << " seconds=" << seconds << '\n';
            }
            out.flush();
            if (!out)
                throw std::runtime_error("Failed writing trajectory");
            if (!correlation_output.empty()) {
                std::ofstream c(correlation_output);
                if (!c)
                    throw std::runtime_error("Cannot open correlation output");
                c << std::setprecision(17) << "lag,time_difference,C_re,C_im\n";
                const auto slots = ss.memory_steps == 0 ? steps : std::min(steps, ss.memory_steps);
                const auto subdivisions = order == 3 ? 4U : 1U;
                const auto count = subdivisions * (slots - 1) + 1;
                for (std::size_t k = 0; k < count; ++k) {
                    const double tau = k * ss.dt / subdivisions;
                    const auto v = bath(tau);
                    c << k << ',' << tau << ',' << v.real() << ',' << v.imag() << '\n';
                }
                c.flush();
                if (!c)
                    throw std::runtime_error("Failed writing correlations");
            }
            const auto r = solver.density();
            std::cout << std::setprecision(12) << "Wrote " << output
                      << "; final trace=" << r.trace()
                      << "; Hermiticity error=" << (r - r.adjoint()).norm() << '\n';
            return 0;
        };
        if (method == "hybrid") {
            static_cast<SolverSettings &>(hybrid_settings) = ss;
            hybrid_settings.prebuild_window = prebuild;
            HybridSolver solver(
                hs, ws, rho, [&bath](double t) { return bath(t); }, hybrid_settings, threads);
            hybrid_settings.local_radius = solver.local_radius();
            return run(solver);
        }
        Solver solver(
            hs, ws, rho, [&bath](double t) { return bath(t); }, ss, order, threads, prebuild);
        return run(solver);
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
