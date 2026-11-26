#include "dyson.hpp"
#include <iostream>
#include <map>
using namespace dyson;
void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
int main() {
    try {
#ifdef _OPENMP
        const std::vector<int> workers = {1, 2, 4, 8};
#else
        const std::vector<int> workers = {1};
#endif
        double worst = 0;
        for (unsigned order : {2U, 3U})
            for (std::size_t d : {2U, 3U, 11U}) {
                auto h = chain_hamiltonian(d, .7), w = chain_coupling(d),
                     rho = localized_density(d);
                if (d == 3) {
                    w(0, 1) = Complex(.1, .17);
                    w(1, 0) = std::conj(w(0, 1));
                }
                auto c = [](double t) { return .2 * std::exp(Complex(-.5, -1.3) * t); };
                SolverSettings s;
                s.dt = .075;
                s.memory_steps = 6;
                s.max_open = 3;
                Solver growing(h, w, rho, c, s, order, 1, false);
                std::vector<std::unique_ptr<Solver>> solvers;
                for (int p : workers) {
                    solvers.emplace_back(new Solver(h, w, rho, c, s, order, p, true));
                    auto &f = *solvers.back();
                    check(f.nonzero_state_count(0) == 1 && f.nonzero_state_count(1) == 0,
                          "Initial nonzero counts");
                    f.prepare();
                    const auto t = f.initialization_seconds();
                    f.prepare();
                    check(t == f.initialization_seconds() && f.steps() == 0,
                          "prepare must be idempotent");
                    check((f.density() - rho).norm() < 1e-14, "prepare changed the state");
                }
                for (int n = 0; n < 9; ++n) {
                    growing.step();
                    for (auto &f : solvers)
                        f->step();
                    for (auto &f : solvers) {
                        const auto e = (f->density() - growing.density()).norm();
                        worst = std::max(worst, e);
                        check(e < 2e-12, "Growing/prebuilt mismatch");
                    }
                    for (unsigned q = 0; q < order; ++q) {
                        const auto expected = solvers.front()->export_states(q);
                        for (auto &f : solvers) {
                            const auto got = f->export_states(q);
                            check(got.size() == expected.size(), "Thread-dependent nonzero count");
                            check(f->nonzero_state_count(q) == got.size(),
                                  "Nonzero count differs from export");
                            for (std::size_t j = 0; j < expected.size(); ++j)
                                check(expected[j].first == got[j].first &&
                                          expected[j].second.data == got[j].second.data,
                                      "Thread-dependent auxiliary matrix");
                        }
                    }
                }
                auto &last = *solvers.back();
                last.set_threads(1);
                last.step();
                solvers.front()->step();
                if (solvers.size() > 1)
                    check((last.density() - solvers.front()->density()).norm() == 0,
                          "Thread resize changed result");
            }
        for (unsigned order : {2U, 3U})
            for (unsigned memory : {1U, 4U, 81U}) {
                auto h = spin_hamiltonian(.3, .7), w = spin_coupling(), rho = localized_density(2);
                auto c = [](double t) { return .1 * std::exp(Complex(-.5, -1.3) * t); };
                SolverSettings s;
                s.dt = .025;
                s.memory_steps = memory;
                s.max_open = 1;
                Solver pre(h, w, rho, c, s, order, workers.back(), true),
                    grow(h, w, rho, c, s, order, 1, false);
                for (unsigned n = 0; n < memory + 2; ++n) {
                    pre.step();
                    grow.step();
                    check((pre.density() - grow.density()).norm() < 2e-12,
                          "Long window or cap-one failure");
                }
                s.max_states = 1;
                bool rejected = false;
                try {
                    Solver limited(h, w, rho, c, s, order, workers.back());
                    limited.prepare();
                } catch (const std::runtime_error &) {
                    rejected = true;
                }
                check(rejected, "State limit must reject temporary or persistent states");
                Solver free(h, w, rho, [](double) { return Complex(0); }, s, order, workers.back());
                free.prepare();
                for (int j = 0; j < 5; ++j)
                    free.step();
                const auto u = expm((-I * 5.0 * s.dt) * h);
                check((free.density() - u * rho * u.adjoint()).norm() < 2e-12, "Zero bath failure");
            }
        std::cout
            << "PASS: both orders, all auxiliary matrices, independent 1/2/4/8-thread builds (when OpenMP enabled)\n"
            << "PASS: complex and diagonal coupling, d=2/3/11, cap=1/3, K=1/4/6/81, growing/prebuilt, state limits\n"
            << "Maximum tested growing/prebuilt density difference=" << worst << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
