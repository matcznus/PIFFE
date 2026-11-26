// Experiment driver: CSV contains the full complex density at each time.
// Solver timings exclude CSV export; external GNU time records process RSS.
#include "hybrid.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using namespace dyson;

#ifndef DYSON_HPC_MAX_VALUES
#define DYSON_HPC_MAX_VALUES 3500000000ULL
#endif
#ifndef DYSON_HPC_MAX_THREADS
#define DYSON_HPC_MAX_THREADS 12
#endif

// Figure 9 driver. The numerical solver is unchanged; this driver raises the
// per-array allocation limit and records progress for the long HPC runs.
int main(int argc, char **argv) {
    try {
        if (argc != 8)
            throw std::invalid_argument("usage: driver dt steps K D r threads output");
        HybridSettings settings;
        settings.dt = std::stod(argv[1]);
        const auto steps = std::stoul(argv[2]);
        const auto K = std::stoul(argv[3]);
        settings.memory_steps = K ? K + 1 : 0;
        settings.max_degree = std::stoul(argv[4]);
        settings.local_radius = std::stoul(argv[5]);
        const int threads = std::stoi(argv[6]);
        if (!steps || threads < 1 || threads > DYSON_HPC_MAX_THREADS || settings.local_radius > 1)
            throw std::invalid_argument("Invalid Figure 9 experiment settings");
        settings.residual_rule = HybridSettings::ResidualRule::manuscript;
        settings.exact_self = true;
        settings.max_states = 50000000;
        settings.max_values = DYSON_HPC_MAX_VALUES;
        settings.influence_panels = 32;
        int actual_threads = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
        {
#pragma omp single
            actual_threads = omp_get_num_threads();
        }
#endif
        if (actual_threads != threads)
            throw std::runtime_error("OpenMP team does not match the requested thread count");
        OhmicSettings bath_settings;
        bath_settings.xi = 1;
        bath_settings.beta = 5;
        bath_settings.omega_c = 2.5;
        bath_settings.omega_max = 10;
        bath_settings.modes = 400;
        const OhmicBath bath(bath_settings);
        constexpr std::size_t levels = 50;
        const auto H = chain_hamiltonian(levels, 1);
        const auto W = chain_coupling(levels);
        const auto initial = localized_density(levels);
        std::ofstream out(argv[7]);
        if (!out)
            throw std::runtime_error("Cannot open trajectory");
        out << std::setprecision(17) << "t";
        for (std::size_t i = 0; i < levels; ++i)
            for (std::size_t j = 0; j < levels; ++j)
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
            for (auto z : rho.data)
                out << ',' << z.real() << ',' << z.imag();
            out << ',' << tr << ',' << he << '\n';
            out.flush();
            if (!out)
                throw std::runtime_error("Cannot write trajectory");
        };
        write();
        std::cerr << "Initialized radius " << settings.local_radius << " with " << actual_threads
                  << " OpenMP threads\n";
        for (std::size_t n = 0; n < steps; ++n) {
            const auto start = Clock::now();
            solver.step();
            step_seconds += std::chrono::duration<double>(Clock::now() - start).count();
            write();
            std::cerr << "step " << n + 1 << '/' << steps << " t=" << solver.time()
                      << " elapsed_seconds="
                      << std::chrono::duration<double>(Clock::now() - begin).count() << '\n';
        }
        out.close();
        if (!out)
            throw std::runtime_error("Cannot close trajectory");
        const double step_setup = solver.initialization_seconds() - setup_before;
        struct rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage))
            throw std::runtime_error("getrusage failed");
        std::cout << std::setprecision(17)
                  << "{\"rule\":\"manuscript\",\"threads\":" << solver.threads()
                  << ",\"actual_threads\":" << actual_threads << ",\"exact_self\":true"
                  << ",\"model\":\"chain\",\"levels\":50,\"omega\":1,\"xi\":1,\"beta\":5"
                  << ",\"omega_c\":2.5,\"omega_max\":10,\"modes\":400,\"panels\":32"
                  << ",\"dt\":" << settings.dt << ",\"steps\":" << steps << ",\"K\":" << K
                  << ",\"D\":" << *settings.max_degree << ",\"r\":" << settings.local_radius
                  << ",\"max_values\":" << settings.max_values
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
