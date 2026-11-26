// Experiment driver: CSV contains the full complex density at each time.
// Solver timings exclude CSV export; external GNU time records process RSS.
#include "hybrid.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using namespace dyson;

// Parameterized spin experiment using the unchanged manuscript recurrence.
int main(int argc, char **argv) {
    try {
        if (argc != 17)
            throw std::invalid_argument(
                "usage: driver dt steps K D r xi beta epsilon delta omega_c omega_max modes threads panels output exact_self");
        HybridSettings settings;
        settings.dt = std::stod(argv[1]);
        const auto steps = std::stoul(argv[2]);
        const auto K = std::stoul(argv[3]);
        settings.memory_steps = K ? K + 1 : 0;
        settings.max_degree = std::stoul(argv[4]);
        settings.local_radius = std::stoul(argv[5]);
        settings.residual_rule = HybridSettings::ResidualRule::manuscript;
        settings.max_states = 50000000;
        settings.max_values = 150000000;
        OhmicSettings bath_settings;
        bath_settings.xi = std::stod(argv[6]);
        bath_settings.beta = std::stod(argv[7]);
        const double epsilon = std::stod(argv[8]);
        const double delta = std::stod(argv[9]);
        bath_settings.omega_c = std::stod(argv[10]);
        bath_settings.omega_max = std::stod(argv[11]);
        bath_settings.modes = std::stoul(argv[12]);
        const int threads = std::stoi(argv[13]);
        settings.influence_panels = std::stoul(argv[14]);
        settings.exact_self = std::stoi(argv[16]) != 0;
        if (!steps || threads < 1 || threads > 10)
            throw std::invalid_argument("Invalid experiment settings");
        const OhmicBath bath(bath_settings);
        const auto H = spin_hamiltonian(epsilon, delta);
        const auto W = spin_coupling();
        const auto initial = localized_density(2);
        std::ofstream out(argv[15]);
        if (!out)
            throw std::runtime_error("Cannot open trajectory");
        out << std::setprecision(17) << "t";
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 2; ++j)
                out << ",rho" << i << '_' << j << "_re,rho" << i << '_' << j << "_im";
        out << ",trace_error,hermiticity_error\n";
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        HybridSolver solver(H, W, initial, [&](double t) { return bath(t); }, settings, threads);
        const double constructor = std::chrono::duration<double>(Clock::now() - begin).count();
        const double setup_before = solver.initialization_seconds();
        double step_seconds = 0, trace_error = 0, hermiticity_error = 0;
        auto write = [&]() {
            const auto rho = solver.density();
            if (!finite(rho))
                throw std::runtime_error("Nonfinite density");
            const double tr = std::abs(rho.trace() - Complex(1));
            const double he = (rho - rho.adjoint()).norm();
            trace_error = std::max(trace_error, tr);
            hermiticity_error = std::max(hermiticity_error, he);
            out << solver.time();
            for (auto value : rho.data)
                out << ',' << value.real() << ',' << value.imag();
            out << ',' << tr << ',' << he << '\n';
        };
        write();
        for (std::size_t n = 0; n < steps; ++n) {
            const auto start = Clock::now();
            solver.step();
            step_seconds += std::chrono::duration<double>(Clock::now() - start).count();
            write();
        }
        out.close();
        if (!out)
            throw std::runtime_error("Cannot write trajectory");
        const double step_setup = solver.initialization_seconds() - setup_before;
        struct rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage))
            throw std::runtime_error("getrusage failed");
        std::cout << std::setprecision(17)
                  << "{\"rule\":\"manuscript\",\"threads\":" << solver.threads()
                  << ",\"exact_self\":" << (settings.exact_self ? "true" : "false")
                  << ",\"epsilon\":" << epsilon << ",\"delta\":" << delta
                  << ",\"xi\":" << bath_settings.xi << ",\"beta\":" << bath_settings.beta
                  << ",\"omega_c\":" << bath_settings.omega_c
                  << ",\"omega_max\":" << bath_settings.omega_max
                  << ",\"modes\":" << bath_settings.modes << ",\"dt\":" << settings.dt
                  << ",\"steps\":" << steps << ",\"K\":" << K << ",\"D\":" << *settings.max_degree
                  << ",\"r\":" << settings.local_radius
                  << ",\"initialization_seconds\":" << constructor + step_setup
                  << ",\"propagation_seconds\":" << step_seconds - step_setup
                  << ",\"total_seconds\":" << constructor + step_seconds
                  << ",\"peak_rss_kib\":" << usage.ru_maxrss
                  << ",\"matrix_bytes\":" << solver.matrix_bytes()
                  << ",\"buffer_bytes\":" << solver.buffer_bytes()
                  << ",\"topology_bytes\":" << solver.topology_bytes()
                  << ",\"max_trace_error\":" << trace_error
                  << ",\"max_hermiticity_error\":" << hermiticity_error << "}\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
