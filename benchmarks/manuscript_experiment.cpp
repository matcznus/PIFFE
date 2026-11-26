// Experiment driver: CSV contains the full complex density at each time.
// Solver timings exclude CSV export; external GNU time records process RSS.
#include "hybrid.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>
using namespace dyson;

// Scientific driver: explicitly select the recurrence in manuscript Section 3.
// Arguments and provenance are saved by run_manuscript_experiments.py.
int main(int argc, char **argv) {
    try {
        if (argc != 13 && argc != 14)
            throw std::invalid_argument(
                "usage: driver dt steps memory_steps D r xi beta levels threads panels output model [exact_self]");
        HybridSettings s;
        s.dt = std::stod(argv[1]);
        const auto steps = std::stoul(argv[2]);
        s.memory_steps = std::stoul(argv[3]);
        s.max_degree = std::stoul(argv[4]);
        s.local_radius = std::stoul(argv[5]);
        s.residual_rule = HybridSettings::ResidualRule::manuscript;
        s.exact_self = argc == 13 || std::stoi(argv[13]) != 0;
        s.max_states = 50000000;
        s.max_values = 150000000;
        OhmicSettings bs;
        bs.xi = std::stod(argv[6]);
        bs.beta = std::stod(argv[7]);
        bs.omega_c = 2.5;
        bs.omega_max = 10;
        bs.modes = 400;
        const auto levels = std::stoul(argv[8]);
        const int threads = std::stoi(argv[9]);
        s.influence_panels = std::stoul(argv[10]);
        const std::string model = argv[12];
        if (!steps || threads < 1 || threads > 10 || (model != "spin" && model != "chain") ||
            (model == "spin" && levels != 2))
            throw std::invalid_argument("Invalid experiment settings");
        const auto H = model == "spin" ? spin_hamiltonian(0, 1) : chain_hamiltonian(levels, 1);
        const auto W = model == "spin" ? spin_coupling() : chain_coupling(levels);
        const auto initial = localized_density(levels);
        const OhmicBath bath(bs);
        std::ofstream out(argv[11]);
        if (!out)
            throw std::runtime_error("Cannot open trajectory");
        out << std::setprecision(17) << "t";
        for (std::size_t i = 0; i < levels; ++i)
            for (std::size_t j = 0; j < levels; ++j)
                out << ",rho" << i << '_' << j << "_re,rho" << i << '_' << j << "_im";
        out << ",trace_error,hermiticity_error\n";
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        HybridSolver solver(H, W, initial, [&](double t) { return bath(t); }, s, threads);
        const double constructor = std::chrono::duration<double>(Clock::now() - begin).count();
        const double setup_before = solver.initialization_seconds();
        double step_seconds = 0, trace_error = 0, hermiticity_error = 0;
        auto write = [&]() {
            const auto rho = solver.density();
            if (!finite(rho))
                throw std::runtime_error("Nonfinite density");
            const double tr = std::abs(rho.trace() - Complex(1)), he = (rho - rho.adjoint()).norm();
            trace_error = std::max(trace_error, tr);
            hermiticity_error = std::max(hermiticity_error, he);
            out << solver.time();
            for (auto z : rho.data)
                out << ',' << z.real() << ',' << z.imag();
            out << ',' << tr << ',' << he << '\n';
        };
        write();
        for (std::size_t n = 0; n < steps; ++n) {
            const auto t = Clock::now();
            solver.step();
            step_seconds += std::chrono::duration<double>(Clock::now() - t).count();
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
                  << ",\"exact_self\":" << (s.exact_self ? "true" : "false")
                  << ",\"initialization_seconds\":" << constructor + step_setup
                  << ",\"propagation_seconds\":" << step_seconds - step_setup
                  << ",\"total_seconds\":" << constructor + step_seconds
                  << ",\"peak_rss_kib\":" << usage.ru_maxrss
                  << ",\"matrix_bytes\":" << solver.matrix_bytes()
                  << ",\"buffer_bytes\":" << solver.buffer_bytes()
                  << ",\"topology_bytes\":" << solver.topology_bytes()
                  << ",\"max_trace_error\":" << trace_error
                  << ",\"max_hermiticity_error\":" << hermiticity_error << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
