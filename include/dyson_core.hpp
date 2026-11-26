#pragma once
// Common matrix, bath and model utilities for the optimized Dyson solver.
// C++17, standard library only. See README.md for conventions and limitations.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Shared dense-matrix utilities, physical models, and bath conventions.
// Bath quadrature resolution is independent of the propagation time step.
namespace dyson {
using Complex = std::complex<double>;
constexpr Complex I{0.0, 1.0};

class Matrix {
  public:
    std::size_t n;
    std::vector<Complex> data; // Row-major, contiguous.
    explicit Matrix(std::size_t dimension = 0) : n(dimension), data(n * n) {}
    Complex &operator()(std::size_t i, std::size_t j) {
        return data.at(i * n + j);
    }
    Complex operator()(std::size_t i, std::size_t j) const {
        return data.at(i * n + j);
    }
    static Matrix identity(std::size_t n) {
        Matrix a(n);
        for (std::size_t j = 0; j < n; ++j)
            a(j, j) = 1.0;
        return a;
    }
    Matrix adjoint() const {
        Matrix a(n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                a(i, j) = std::conj((*this)(j, i));
        return a;
    }
    Matrix &operator+=(const Matrix &b) {
        if (n != b.n)
            throw std::invalid_argument("Matrix dimension mismatch");
        for (std::size_t k = 0; k < data.size(); ++k)
            data[k] += b.data[k];
        return *this;
    }
    double norm() const { // Frobenius norm, scaled to avoid overflow.
        double v = 0.0;
        for (auto z : data)
            v = std::hypot(v, std::abs(z));
        return v;
    }
    Complex trace() const {
        Complex v = 0.0;
        for (std::size_t j = 0; j < n; ++j)
            v += (*this)(j, j);
        return v;
    }
};
inline Matrix operator+(Matrix a, const Matrix &b) {
    a += b;
    return a;
}
inline Matrix operator*(Complex c, Matrix a) {
    for (auto &z : a.data)
        z *= c;
    return a;
}
inline Matrix operator-(Matrix a, const Matrix &b) {
    return a + (-1.0) * b;
}
inline Matrix operator*(const Matrix &a, const Matrix &b) {
    if (a.n != b.n)
        throw std::invalid_argument("Matrix dimension mismatch");
    Matrix c(a.n);
    for (std::size_t i = 0; i < a.n; ++i)
        for (std::size_t k = 0; k < a.n; ++k) {
            const auto aik = a(i, k);
            for (std::size_t j = 0; j < a.n; ++j)
                c(i, j) += aik * b(k, j);
        }
    return c;
}
inline bool finite(const Matrix &a) {
    for (auto z : a.data)
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag()))
            return false;
    return true;
}
// Scaling and squaring with a converged Taylor series. Only small system
// matrices are exponentiated, once per solver; no bath matrix is constructed.
inline Matrix expm(Matrix a) {
    if (!finite(a))
        throw std::invalid_argument("Nonfinite matrix exponential input");
    double one_norm = 0.0;
    for (std::size_t j = 0; j < a.n; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < a.n; ++i)
            s += std::abs(a(i, j));
        one_norm = std::max(one_norm, s);
    }
    const int scale = one_norm > 0.5 ? static_cast<int>(std::ceil(std::log2(one_norm / 0.5))) : 0;
    a = std::ldexp(1.0, -scale) * a;
    Matrix sum = Matrix::identity(a.n), term = sum;
    bool converged = false;
    for (int k = 1; k <= 80; ++k) {
        term = (1.0 / k) * (term * a);
        sum += term;
        if (term.norm() <= 2e-16 * sum.norm()) {
            converged = true;
            break;
        }
    }
    if (!converged)
        throw std::runtime_error("Matrix exponential did not converge");
    for (int k = 0; k < scale; ++k)
        sum = sum * sum;
    return sum;
}

struct OhmicSettings {
    double xi = 0.2;                      // Kondo parameter, nonnegative.
    double omega_c = 2.5;                 // Exponential cutoff scale.
    double omega_max = 25.0;              // Upper bath frequency, an independent cutoff.
    double beta = 5.0;                    // Inverse temperature; +infinity means T=0.
    std::size_t modes = 400;              // L in paper equation (7.3).
    bool continuum = false;               // Otherwise exactly use (7.3)-(7.4).
    std::size_t quadrature_panels = 4096; // Even; continuum Simpson integration.
};

class OhmicBath {
    OhmicSettings settings_;
    std::vector<double> frequencies_, real_weights_, imaginary_weights_;

  public:
    explicit OhmicBath(OhmicSettings s) : settings_(s) {
        if (!(s.xi >= 0.0) || !std::isfinite(s.xi) || !(s.omega_c > 0.0) ||
            !std::isfinite(s.omega_c) || !(s.omega_max > 0.0) || !std::isfinite(s.omega_max) ||
            !(s.beta > 0.0) || s.modes == 0 || s.quadrature_panels < 2 ||
            s.quadrature_panels % 2 != 0)
            throw std::invalid_argument("Invalid Ohmic bath parameters");
        if (s.xi == 0.0)
            return;
        if (!s.continuum) {
            const double f = -std::expm1(-s.omega_max / s.omega_c);
            for (std::size_t j = 1; j <= s.modes; ++j) {
                // Set the final node explicitly: avoids log(0) when f rounds to 1.
                const double w =
                    j == s.modes ? s.omega_max
                                 : -s.omega_c * std::log1p(-f * static_cast<double>(j) / s.modes);
                const double weight = 0.5 * s.xi * s.omega_c * f * w / s.modes;
                frequencies_.push_back(w);
                imaginary_weights_.push_back(weight);
                real_weights_.push_back(weight / std::tanh(0.5 * s.beta * w));
            }
        } else {
            const double dw = s.omega_max / s.quadrature_panels;
            for (std::size_t j = 0; j <= s.quadrature_panels; ++j) {
                const double w = j * dw;
                const double quadrature =
                    dw / 3.0 * ((j == 0 || j == s.quadrature_panels) ? 1 : (j % 2 ? 4 : 2));
                const double density = 0.5 * s.xi * w * std::exp(-w / s.omega_c);
                const double thermal = w == 0 ? (std::isinf(s.beta) ? 0.0 : s.xi / s.beta)
                                              : density / std::tanh(0.5 * s.beta * w);
                frequencies_.push_back(w);
                real_weights_.push_back(quadrature * thermal);
                imaginary_weights_.push_back(quadrature * density);
            }
        }
    }
    // C(t,s)=C(t-s)=<W_b(t) W_b(s)>; C(-tau)=conj(C(tau)).
    Complex operator()(double tau) const {
        long double re = 0.0L, im = 0.0L;
        for (std::size_t j = 0; j < frequencies_.size(); ++j) {
            const double phase = frequencies_[j] * tau;
            re += real_weights_[j] * std::cos(phase);
            im -= imaginary_weights_[j] * std::sin(phase);
        }
        return {static_cast<double>(re), static_cast<double>(im)};
    }
    // Exact pure-dephasing coherence magnitude for H_s diagonal and W_s=sigma_z.
    double dephasing_factor(double t) const {
        long double exponent = 0.0L;
        for (std::size_t j = 0; j < frequencies_.size(); ++j) {
            const double w = frequencies_[j];
            const double kernel =
                w == 0 ? t * t / 2.0 : 2.0 * std::pow(std::sin(w * t / 2.0) / w, 2);
            exponent += 4.0 * real_weights_[j] * kernel;
        }
        return std::exp(-static_cast<double>(exponent));
    }
};

struct SolverSettings {
    double dt = 0.1;
    std::size_t memory_steps = 0; // 0 = no memory cutoff; otherwise retain K midpoint slots.
    std::size_t max_open = 0;     // 0 = no open-vertex cutoff; otherwise an extra approximation.
    std::size_t max_states =
        1000000; // Per store, including temporaries; fail, never silently truncate.
};

inline Matrix spin_hamiltonian(double epsilon, double delta) {
    Matrix h(2);
    h(0, 0) = epsilon;
    h(1, 1) = -epsilon;
    h(0, 1) = h(1, 0) = delta;
    return h;
}
inline Matrix spin_coupling() {
    Matrix w(2);
    w(0, 0) = 1.0;
    w(1, 1) = -1.0;
    return w;
}
inline Matrix chain_hamiltonian(std::size_t n, double omega) {
    if (n < 2)
        throw std::invalid_argument("Chain needs at least two levels");
    Matrix h(n);
    for (std::size_t j = 0; j + 1 < n; ++j)
        h(j, j + 1) = h(j + 1, j) = omega;
    return h;
}
inline Matrix chain_coupling(std::size_t n) {
    if (n < 2)
        throw std::invalid_argument("Chain needs at least two levels");
    Matrix w(n);
    for (std::size_t j = 0; j < n; ++j)
        w(j, j) = -1.0 + 2.0 * j / (n - 1);
    return w;
}
inline Matrix localized_density(std::size_t n, std::size_t site = 0) {
    if (site >= n)
        throw std::invalid_argument("Initial site outside system");
    Matrix rho(n);
    rho(site, site) = 1.0;
    return rho;
}
} // namespace dyson
