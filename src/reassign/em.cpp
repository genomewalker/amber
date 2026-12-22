#include "em.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace amber::reassign {
namespace {
using Vector = std::vector<double>;

// The last component models a fragment without a suitable placement.
// Keep it out of the final placement probabilities and SQUAREM differences.
double log_add(double a, double b) {
    double d = std::abs(a - b);
    return std::max(a, b) + (d > 20 ? 0 : std::log1p(std::exp(-d)));
}

void normalize(Vector& x) {
    double total = 0;
    for (double& v : x)
        total += (v = std::max(v, 1e-15));
    for (double& v : x)
        v /= total;
}

Vector log_weights(Vector x, double floor = 1e-15) {
    for (double& v : x)
        v = std::log(std::max(v, floor));
    return x;
}

double likelihood(const Pool& p, const Vector& x) {
    const auto w = log_weights(x);
    double total = 0;
    for (size_t i = 0; i < p.n_reads(); ++i) {
        double z = -1e20, best = -1e20;
        for (size_t k = p.read_starts[i]; k < p.read_starts[i + 1]; ++k) {
            z = log_add(z, w[p.refs[k]] + p.scores[k]);
            best = std::max(best, double(p.scores[k]));
        }
        total += log_add(z, w.back() + best - 2);
    }
    return total / p.n_reads();
}

void step(const Pool& p, Vector& x, int workers) {
    const auto w = log_weights(x);
    std::vector<Vector> partial(workers, Vector(x.size()));
// Fixed ranges and reduction order for a given thread count.
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int t = 0; t < workers; ++t) {
        auto& counts = partial[t];
        for (size_t i = t * p.n_reads() / workers; i < (t + 1) * p.n_reads() / workers; ++i) {
            const size_t a = p.read_starts[i], b = p.read_starts[i + 1];
            double peak = -1e20, best = -1e20;
            for (size_t k = a; k < b; ++k) {
                peak = std::max(peak, w[p.refs[k]] + p.scores[k]);
                best = std::max(best, double(p.scores[k]));
            }
            double sum = 0;
            for (size_t k = a; k < b; ++k)
                sum += std::exp(w[p.refs[k]] + p.scores[k] - peak);
            sum += std::exp(w.back() + (best - 2) - peak);
            double z = peak + std::log(sum);
            auto add = [&](size_t j, double l) {
                counts[j] += std::clamp(std::exp(l - z), 1e-12, 0.999);
            };
            for (size_t k = a; k < b; ++k)
                add(p.refs[k], w[p.refs[k]] + p.scores[k]);
            add(p.n_refs, w.back() + best - 2);
        }
    }
    std::fill(x.begin(), x.end(), 0);
    for (const auto& counts : partial)
        for (size_t j = 0; j < x.size(); ++j)
            x[j] += counts[j];
    double total = 0;
    for (double& v : x)
        total += (v += 0.01);
    for (double& v : x)
        v /= total;
    normalize(x);
}

double accelerate(const Pool& p, Vector& x, int workers) {
    const Vector start = x;
    step(p, x, workers);
    const Vector first = x;
    step(p, x, workers);
    const Vector second = x;
    const double baseline = likelihood(p, x);
    Vector r(p.n_refs), v(p.n_refs);
    double rv = 0, vv = 0;
    for (size_t j = 0; j < p.n_refs; ++j) {
        r[j] = first[j] - start[j];
        v[j] = second[j] - first[j] - r[j];
        rv += r[j] * v[j];
        vv += v[j] * v[j];
    }
    if (vv <= 1e-30 || -rv / vv > -1)
        return baseline;
    const double alpha = std::max(-300., -rv / vv);
    const double tolerance = baseline == 0 ? 1e-8 : 1e-6 * std::abs(baseline);
    for (int attempt = 0; attempt < 5; ++attempt) {
        double a = attempt ? -1 + std::ldexp(alpha + 1, -attempt) : alpha;
        if (attempt && a > -1.01)
            break;
        double total = 0;
        for (size_t j = 0; j < p.n_refs; ++j) {
            x[j] = std::max(start[j] - 2 * a * r[j] + a * a * v[j], 1e-15);
            total += x[j];
        }
        for (size_t j = 0; j < p.n_refs; ++j)
            x[j] /= total;
        x.back() = second.back();
        normalize(x);
        step(p, x, workers);
        const double ll = likelihood(p, x);
        if (ll >= baseline - tolerance)
            return ll;
    }
    // b03a35e restores the unassigned component only after normalization.
    std::copy_n(second.begin(), p.n_refs, x.begin());
    normalize(x);
    x.back() = second.back();
    return baseline;
}
} // namespace

Fit fit(const Pool& p, size_t threads) {
    if (!p.n_refs || !p.n_reads())
        throw std::runtime_error("No eligible placements");
    const int workers = std::min(p.n_reads(), std::max(size_t(1), threads));
    Fit result;
    Vector x(p.n_refs, 1.0 / p.n_refs);
    x.push_back(0.05);
    double previous = likelihood(p, x);
    for (size_t i = 0; i < 50; ++i) {
        const auto old = x;
        if (i < 2)
            step(p, x, workers);
        const double ll = i < 2 ? likelihood(p, x) : accelerate(p, x, workers);
        double change = 0;
        for (size_t j = 0; j < p.n_refs; ++j)
            change += (x[j] - old[j]) * (x[j] - old[j]);
        result.iterations = i + 1;
        if (i >= 4 && std::abs(ll - previous) / std::max(1., std::abs(ll)) <= 1e-6 &&
            std::sqrt(change) <= 1e-3) {
            result.converged = true;
            break;
        }
        previous = ll;
    }
    x.pop_back();
    double total = 0;
    for (double& v : x)
        total += (v = std::pow(v, 0.7));
    for (double& v : x)
        v /= total;
    const auto w = log_weights(x, 1e-12);
    result.zp.resize(p.refs.size());
    for (size_t i = 0; i < p.n_reads(); ++i) {
        const size_t a = p.read_starts[i], b = p.read_starts[i + 1];
        if (b == a + 1) {
            result.zp[a] = 1;
            continue;
        }
        double z = -1e20;
        for (size_t k = a; k < b; ++k)
            z = log_add(z, w[p.refs[k]] + p.scores[k]);
        for (size_t k = a; k < b; ++k) {
            double q = std::exp(w[p.refs[k]] + p.scores[k] - z);
            if (q >= 1e-6)
                result.zp[k] = std::min(q, 0.999);
        }
    }
    return result;
}
} // namespace amber::reassign
