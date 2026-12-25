#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "neptrainkit/native/parallel.hpp"
#include "neptrainkit/native/periodic_neighbors.hpp"

namespace py = pybind11;

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kMomentEps = 1.0e-7;

std::array<double, 3> symmetric_eigenvalues(std::array<double, 9> matrix) {
    for (int sweep = 0; sweep < 12; ++sweep) {
        int p = 0;
        int q = 1;
        double maximum = std::abs(matrix[1]);
        for (const auto pair : {std::array<int, 2>{{0, 2}}, std::array<int, 2>{{1, 2}}}) {
            const double value = std::abs(matrix[pair[0] * 3 + pair[1]]);
            if (value > maximum) {
                maximum = value;
                p = pair[0];
                q = pair[1];
            }
        }
        if (maximum < 1.0e-12) break;
        const double app = matrix[p * 3 + p];
        const double aqq = matrix[q * 3 + q];
        const double apq = matrix[p * 3 + q];
        const double angle = 0.5 * std::atan2(2.0 * apq, aqq - app);
        const double cosine = std::cos(angle);
        const double sine = std::sin(angle);
        for (int row = 0; row < 3; ++row) {
            if (row == p || row == q) continue;
            const double arp = matrix[row * 3 + p];
            const double arq = matrix[row * 3 + q];
            matrix[row * 3 + p] = matrix[p * 3 + row] = cosine * arp - sine * arq;
            matrix[row * 3 + q] = matrix[q * 3 + row] = sine * arp + cosine * arq;
        }
        matrix[p * 3 + p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq;
        matrix[q * 3 + q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq;
        matrix[p * 3 + q] = matrix[q * 3 + p] = 0.0;
    }
    std::array<double, 3> values{{matrix[0], matrix[4], matrix[8]}};
    std::sort(values.begin(), values.end());
    return values;
}

std::array<double, 9> inverse_cell(const float* cell) {
    const double determinant =
        cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
        cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
        cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
    if (std::abs(determinant) <= 1.0e-12) {
        throw std::invalid_argument("periodic cell must be invertible");
    }
    const double scale = 1.0 / determinant;
    return {{
        (cell[4] * cell[8] - cell[5] * cell[7]) * scale,
        (cell[2] * cell[7] - cell[1] * cell[8]) * scale,
        (cell[1] * cell[5] - cell[2] * cell[4]) * scale,
        (cell[5] * cell[6] - cell[3] * cell[8]) * scale,
        (cell[0] * cell[8] - cell[2] * cell[6]) * scale,
        (cell[2] * cell[3] - cell[0] * cell[5]) * scale,
        (cell[3] * cell[7] - cell[4] * cell[6]) * scale,
        (cell[1] * cell[6] - cell[0] * cell[7]) * scale,
        (cell[0] * cell[4] - cell[1] * cell[3]) * scale,
    }};
}

std::vector<std::array<double, 3>> compute_fractional_positions(
    const float* positions,
    const std::int64_t atom_count,
    const float* cell,
    const bool* pbc
) {
    std::vector<std::array<double, 3>> fractional(static_cast<std::size_t>(atom_count));
    if (atom_count <= 0 || (!pbc[0] && !pbc[1] && !pbc[2])) {
        return fractional;
    }
    const auto inverse = inverse_cell(cell);
    for (std::int64_t atom = 0; atom < atom_count; ++atom) {
        for (int axis = 0; axis < 3; ++axis) {
            const double value =
                positions[atom * 3] * inverse[axis] +
                positions[atom * 3 + 1] * inverse[3 + axis] +
                positions[atom * 3 + 2] * inverse[6 + axis];
            fractional[static_cast<std::size_t>(atom)][axis] = value - std::floor(value);
        }
    }
    return fractional;
}

std::pair<double, std::array<int, 3>> compute_q_peak(
    const std::vector<std::int64_t>& atoms,
    const std::vector<std::array<double, 3>>& fractional,
    const float* spins,
    const std::vector<double>& magnitudes,
    const std::int64_t active_count,
    const double total_magnitude,
    const bool* pbc,
    const int q_max
) {
    double q_peak = 0.0;
    std::array<int, 3> q_vector{{0, 0, 0}};
    if (active_count <= 1 || total_magnitude <= kMomentEps ||
        (!pbc[0] && !pbc[1] && !pbc[2])) {
        return {q_peak, q_vector};
    }
    const double total_sq = total_magnitude * total_magnitude;
    std::vector<std::array<int, 3>> q_list;
    const int h_lo = pbc[0] ? -q_max : 0;
    const int h_hi = pbc[0] ? q_max : 0;
    const int k_lo = pbc[1] ? -q_max : 0;
    const int k_hi = pbc[1] ? q_max : 0;
    const int l_lo = pbc[2] ? -q_max : 0;
    const int l_hi = pbc[2] ? q_max : 0;
    for (int h = h_lo; h <= h_hi; ++h) {
        for (int k = k_lo; k <= k_hi; ++k) {
            for (int l = l_lo; l <= l_hi; ++l) {
                if (h == 0 && k == 0 && l == 0) continue;
                if (h < 0 || (h == 0 && k < 0) || (h == 0 && k == 0 && l < 0)) continue;
                q_list.push_back({{h, k, l}});
            }
        }
    }
    if (q_list.empty()) {
        return {q_peak, q_vector};
    }

    std::vector<double> intensities(q_list.size(), -1.0);
    const std::size_t min_chunk = std::max<std::size_t>(
        1, 4096 / std::max<std::size_t>(1, atoms.size())
    );
    neptrainkit::native::parallel_for_chunks(
        q_list.size(),
        0,
        [&](std::size_t begin_q, std::size_t end_q) {
            for (std::size_t idx = begin_q; idx < end_q; ++idx) {
                const int h = q_list[idx][0];
                const int k = q_list[idx][1];
                const int l = q_list[idx][2];
                std::array<double, 3> real{{0.0, 0.0, 0.0}};
                std::array<double, 3> imaginary{{0.0, 0.0, 0.0}};
                double one_q_cos = 0.0;
                double one_q_sin = 0.0;
                double two_q_cos = 0.0;
                double two_q_sin = 0.0;
                for (const std::int64_t atom : atoms) {
                    const double mag = magnitudes[static_cast<std::size_t>(atom)];
                    if (mag <= kMomentEps) continue;
                    const auto& value = fractional[static_cast<std::size_t>(atom)];
                    const double phase = kTwoPi * (h * value[0] + k * value[1] + l * value[2]);
                    const double cosine = std::cos(phase);
                    const double sine = std::sin(phase);
                    for (int axis = 0; axis < 3; ++axis) {
                        const double component = static_cast<double>(spins[atom * 3 + axis]);
                        real[axis] += component * cosine;
                        imaginary[axis] += component * sine;
                    }
                    one_q_cos += mag * cosine;
                    one_q_sin += mag * sine;
                    two_q_cos += mag * (2.0 * cosine * cosine - 1.0);
                    two_q_sin += mag * (2.0 * sine * cosine);
                }
                // Skip exact structural Bragg aliases of q = (0, 0, 0) where
                // exp(i 2*pi q.r_i) is constant across all active spin sites.
                const double one_q_coherence =
                    std::sqrt(one_q_cos * one_q_cos + one_q_sin * one_q_sin) / total_magnitude;
                if (one_q_coherence >= 1.0 - 1.0e-5) continue;

                double intensity_raw = 0.0;
                for (int axis = 0; axis < 3; ++axis) {
                    intensity_raw += real[axis] * real[axis] + imaginary[axis] * imaginary[axis];
                }
                // Self-conjugate wavevectors (2q == G) have gamma == 1, giving
                // S(q) = |M(q)|^2 / M_tot^2 without doubling; conjugate pairs
                // (+q, -q) with gamma == 0 give S(q) = 2 |M(q)|^2 / M_tot^2.
                // By Cauchy-Schwarz, |M(q)|^2 <= 0.5 * (1 + gamma) * M_tot^2.
                const double gamma = std::min(
                    1.0,
                    std::sqrt(two_q_cos * two_q_cos + two_q_sin * two_q_sin) / total_magnitude
                );
                const double denom = 0.5 * (1.0 + gamma) * total_sq;
                intensities[idx] = denom > 0.0
                    ? std::min(1.0, intensity_raw / denom)
                    : 0.0;
            }
        },
        min_chunk
    );

    for (std::size_t idx = 0; idx < q_list.size(); ++idx) {
        const double intensity = intensities[idx];
        if (intensity < 0.0) continue;
        const auto& candidate_vec = q_list[idx];
        const int q_norm_sq =
            candidate_vec[0] * candidate_vec[0] +
            candidate_vec[1] * candidate_vec[1] +
            candidate_vec[2] * candidate_vec[2];
        const int best_norm_sq =
            q_vector[0] * q_vector[0] +
            q_vector[1] * q_vector[1] +
            q_vector[2] * q_vector[2];
        const bool strictly_better = intensity > q_peak + 1.0e-9;
        const bool tied_shorter =
            (q_peak > 0.0) &&
            (std::abs(intensity - q_peak) <= 1.0e-9) &&
            (q_norm_sq < best_norm_sq ||
             (q_norm_sq == best_norm_sq && candidate_vec < q_vector));
        if (strictly_better || tied_shorter) {
            q_peak = strictly_better ? intensity : std::max(q_peak, intensity);
            q_vector = candidate_vec;
        }
    }
    return {q_peak, q_vector};
}

struct ShellSlice {
    std::size_t begin;
    std::size_t end;
};

template <typename NeighborT>
std::vector<ShellSlice> split_neighbor_shells(
    const std::vector<NeighborT>& row,
    const int max_shells,
    const double shell_gap_ratio
) {
    std::vector<ShellSlice> shells;
    if (row.empty() || max_shells <= 0) return shells;
    shells.reserve(static_cast<std::size_t>(max_shells));

    const double delta = shell_gap_ratio - 1.0;
    const double hard_span_cap = 1.0 + 1.35 * delta;
    const double adaptive_dev = 1.0 + 0.55 * delta;
    const double adaptive_step = 1.0 + 0.35 * delta;
    constexpr double kDistEps = 1.0e-9;

    std::size_t shell_begin = 0;
    double d_start = static_cast<double>(row[0].distance);
    double d_sum = d_start;

    for (std::size_t idx = 1; idx < row.size(); ++idx) {
        const double d = static_cast<double>(row[idx].distance);
        const double d_prev = static_cast<double>(row[idx - 1].distance);
        const std::size_t count = idx - shell_begin;
        const double d_mean = d_sum / static_cast<double>(count);

        bool split = false;
        if (d_start > kDistEps && d_prev > kDistEps && d_mean > kDistEps) {
            const double step_ratio = d / d_prev;
            const double dev_ratio = d / d_mean;
            const double span_ratio = d / d_start;
            const double step_frac = step_ratio - 1.0;

            const bool is_hard_break =
                (step_ratio > shell_gap_ratio) ||
                (dev_ratio > shell_gap_ratio) ||
                (span_ratio > hard_span_cap);

            bool is_adaptive_break = false;
            if (count >= 2 && dev_ratio > adaptive_dev && step_ratio > adaptive_step) {
                const double mean_intra =
                    ((d_prev / d_start) - 1.0) / static_cast<double>(count - 1);
                if (step_frac > 2.5 * mean_intra) {
                    is_adaptive_break = true;
                }
            }
            split = is_hard_break || is_adaptive_break;
        }

        if (split) {
            shells.push_back({shell_begin, idx});
            if (static_cast<int>(shells.size()) >= max_shells) {
                return shells;
            }
            shell_begin = idx;
            d_start = d;
            d_sum = d;
        } else {
            d_sum += d;
        }
    }

    if (shell_begin < row.size() && static_cast<int>(shells.size()) < max_shells) {
        shells.push_back({shell_begin, row.size()});
    }
    return shells;
}

std::string coupling_label_from_correlation(const double correlation) {
    if (correlation >= 0.50) return "parallel";
    if (correlation <= -0.50) return "antiparallel";
    return "mixed";
}

std::pair<std::string, std::string> classify_order(
    const std::int64_t active_count,
    const double net_ratio,
    const double collinearity,
    const double coplanarity,
    const double neighbor_correlation,
    const double antiparallel_fraction,
    const double q_peak
) {
    if (active_count == 0) return {"low_moment", "strong"};
    if (active_count < 2) return {"unresolved", "unresolved"};
    if (collinearity >= 0.90) {
        if (net_ratio >= 0.82 && neighbor_correlation >= 0.20) {
            return {"fm", net_ratio >= 0.92 ? "strong" : "mixed"};
        }
        if (net_ratio <= 0.20 && (
                q_peak >= 0.45 || neighbor_correlation <= -0.25 ||
                antiparallel_fraction >= 0.20)) {
            const bool strong = q_peak >= 0.45 && antiparallel_fraction >= 0.20;
            return {"afm", strong ? "strong" : "mixed"};
        }
        if (net_ratio < 0.82 && antiparallel_fraction >= 0.20 && (
                q_peak >= 0.35 || neighbor_correlation < -0.05)) {
            return {"ferrimagnetic", "strong"};
        }
        return {"unresolved", "unresolved"};
    }
    if (q_peak >= 0.45 && coplanarity >= 0.72) {
        return {"noncollinear", q_peak >= 0.70 ? "strong" : "mixed"};
    }
    if (q_peak >= 0.32 || std::abs(neighbor_correlation) >= 0.30) {
        return {"noncollinear", "mixed"};
    }
    if (net_ratio <= 0.25 && q_peak <= 0.22 &&
        std::abs(neighbor_correlation) <= 0.15) {
        return {"pm_like", "strong"};
    }
    return {"unresolved", "unresolved"};
}

struct MagneticOrderResult {
    std::int64_t active_count = 0;
    double mean_magnitude = 0.0;
    double moment_std = 0.0;
    double net_ratio = 0.0;
    double collinearity = 0.0;
    double coplanarity = 0.0;
    double neighbor_correlation = 0.0;
    double neighbor_abs_correlation = 0.0;
    double parallel_fraction = 0.0;
    double antiparallel_fraction = 0.0;
    double q_peak = 0.0;
    std::array<int, 3> q_vector{{0, 0, 0}};
    std::string order_label;
    std::string confidence_state;
};

struct ElementRow {
    std::int16_t atomic_number = 0;
    std::int64_t atom_count = 0;
    std::int64_t active_count = 0;
    double mean_magnitude = 0.0;
    double net_ratio = 0.0;
    double collinearity = 0.0;
    double intra_correlation = 0.0;
    std::int64_t intra_pair_count = 0;
    double q_peak = 0.0;
    std::array<int, 3> q_vector{{0, 0, 0}};
    std::string label;
};

struct PairRow {
    std::int16_t atomic_number_a = 0;
    std::int16_t atomic_number_b = 0;
    std::int64_t pair_count = 0;
    double correlation = 0.0;
    std::string label;
};

py::tuple magnetic_order_evidence(
    py::array_t<float, py::array::c_style | py::array::forcecast> positions_array,
    py::array_t<float, py::array::c_style | py::array::forcecast> cell_array,
    py::array_t<bool, py::array::c_style | py::array::forcecast> pbc_array,
    py::array_t<float, py::array::c_style | py::array::forcecast> spins_array,
    const int requested_neighbors,
    const int q_max
) {
    if (positions_array.ndim() != 2 || positions_array.shape(1) != 3 ||
        spins_array.ndim() != 2 || spins_array.shape(1) != 3 ||
        positions_array.shape(0) != spins_array.shape(0) ||
        cell_array.ndim() != 2 || cell_array.shape(0) != 3 || cell_array.shape(1) != 3 ||
        pbc_array.ndim() != 1 || pbc_array.shape(0) != 3) {
        throw py::value_error("positions, spins, cell, and pbc must have shapes (N,3), (N,3), (3,3), and (3,)");
    }
    if (requested_neighbors <= 0 || q_max <= 0) {
        throw py::value_error("neighbors and q_max must be positive");
    }
    const std::int64_t atom_count = static_cast<std::int64_t>(positions_array.shape(0));
    const float* spins = spins_array.data();
    MagneticOrderResult result;
    {
    py::gil_scoped_release release;
    std::vector<double> magnitudes(static_cast<std::size_t>(atom_count), 0.0);
    std::vector<std::array<double, 3>> unit_spins(static_cast<std::size_t>(atom_count));
    std::int64_t active_count = 0;
    double total_magnitude = 0.0;
    double sum_squared_magnitude = 0.0;
    std::array<double, 3> net{{0.0, 0.0, 0.0}};
    std::array<double, 9> orientation{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};

    for (std::int64_t atom = 0; atom < atom_count; ++atom) {
        const double x = spins[atom * 3];
        const double y = spins[atom * 3 + 1];
        const double z = spins[atom * 3 + 2];
        const double magnitude = std::sqrt(x * x + y * y + z * z);
        magnitudes[static_cast<std::size_t>(atom)] = magnitude;
        total_magnitude += magnitude;
        sum_squared_magnitude += magnitude * magnitude;
        net[0] += x;
        net[1] += y;
        net[2] += z;
        if (magnitude <= kMomentEps) continue;
        ++active_count;
        auto& unit = unit_spins[static_cast<std::size_t>(atom)];
        unit = {{x / magnitude, y / magnitude, z / magnitude}};
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                orientation[row * 3 + column] += unit[row] * unit[column];
            }
        }
    }
    const double mean_magnitude = atom_count > 0 ? total_magnitude / atom_count : 0.0;
    const double variance = atom_count > 0
        ? std::max(0.0, sum_squared_magnitude / atom_count - mean_magnitude * mean_magnitude)
        : 0.0;
    const double net_ratio = total_magnitude > kMomentEps
        ? std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]) / total_magnitude
        : 0.0;
    double collinearity = 0.0;
    double coplanarity = 0.0;
    if (active_count > 0) {
        for (double& value : orientation) value /= active_count;
        const auto eigenvalues = symmetric_eigenvalues(orientation);
        collinearity = std::max(0.0, std::min(1.0, eigenvalues[2]));
        coplanarity = std::max(0.0, std::min(1.0, 1.0 - 3.0 * eigenvalues[0]));
    }

    double neighbor_correlation = 0.0;
    double neighbor_abs_correlation = 0.0;
    std::int64_t parallel_count = 0;
    std::int64_t antiparallel_count = 0;
    std::int64_t pair_count = 0;
    if (atom_count > 1 && active_count > 1) {
        const neptrainkit::native::PeriodicNeighborSearch<float> search(
            positions_array.data(), atom_count, cell_array.data(), pbc_array.data());
        const auto neighbors = search.query_knn(std::min<int>(requested_neighbors, atom_count - 1));
        for (std::int64_t atom = 0; atom < atom_count; ++atom) {
            if (magnitudes[static_cast<std::size_t>(atom)] <= kMomentEps) continue;
            const auto& left = unit_spins[static_cast<std::size_t>(atom)];
            for (const auto& neighbor : neighbors[static_cast<std::size_t>(atom)]) {
                const std::int64_t source = neighbor.source;
                if (source < 0 || magnitudes[static_cast<std::size_t>(source)] <= kMomentEps) continue;
                const auto& right = unit_spins[static_cast<std::size_t>(source)];
                const double dot = std::max(-1.0, std::min(1.0,
                    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]));
                neighbor_correlation += dot;
                neighbor_abs_correlation += std::abs(dot);
                parallel_count += dot >= 0.80;
                antiparallel_count += dot <= -0.80;
                ++pair_count;
            }
        }
    }
    if (pair_count > 0) {
        neighbor_correlation /= pair_count;
        neighbor_abs_correlation /= pair_count;
    }
    const double parallel_fraction = pair_count > 0 ? static_cast<double>(parallel_count) / pair_count : 0.0;
    const double antiparallel_fraction = pair_count > 0 ? static_cast<double>(antiparallel_count) / pair_count : 0.0;

    double q_peak = 0.0;
    std::array<int, 3> q_vector{{0, 0, 0}};
    if (active_count > 1 && total_magnitude > kMomentEps) {
        const auto fractional = compute_fractional_positions(
            positions_array.data(), atom_count, cell_array.data(), pbc_array.data());
        std::vector<std::int64_t> all_atoms(static_cast<std::size_t>(atom_count));
        for (std::int64_t atom = 0; atom < atom_count; ++atom) {
            all_atoms[static_cast<std::size_t>(atom)] = atom;
        }
        const auto q_result = compute_q_peak(
            all_atoms, fractional, spins, magnitudes, active_count,
            total_magnitude, pbc_array.data(), q_max);
        q_peak = q_result.first;
        q_vector = q_result.second;
    }
    const auto classification = classify_order(
        active_count, net_ratio, collinearity, coplanarity,
        neighbor_correlation, antiparallel_fraction, q_peak);
    result.active_count = active_count;
    result.mean_magnitude = mean_magnitude;
    result.moment_std = std::sqrt(variance);
    result.net_ratio = net_ratio;
    result.collinearity = collinearity;
    result.coplanarity = coplanarity;
    result.neighbor_correlation = neighbor_correlation;
    result.neighbor_abs_correlation = neighbor_abs_correlation;
    result.parallel_fraction = parallel_fraction;
    result.antiparallel_fraction = antiparallel_fraction;
    result.q_peak = q_peak;
    result.q_vector = q_vector;
    result.order_label = classification.first;
    result.confidence_state = classification.second;
    }
    return py::make_tuple(
        result.active_count, result.mean_magnitude, result.moment_std, result.net_ratio,
        result.collinearity, result.coplanarity, result.neighbor_correlation,
        result.neighbor_abs_correlation, result.parallel_fraction,
        result.antiparallel_fraction, result.q_peak,
        result.q_vector[0], result.q_vector[1], result.q_vector[2],
        result.order_label, result.confidence_state);
}

std::string classify_element_order(
    const std::int64_t active_count,
    const double net_ratio,
    const double collinearity,
    const double coplanarity,
    const double q_peak,
    const double intra_correlation,
    const std::int64_t intra_pair_count
) {
    if (active_count == 0) return "low_moment";
    if (active_count < 2) return "insufficient";
    if (collinearity >= 0.90) {
        if (net_ratio >= 0.80) return "aligned";
        if (net_ratio <= 0.20 && (
                q_peak >= 0.45 ||
                (intra_pair_count > 0 && intra_correlation <= -0.25))) {
            return "compensated";
        }
        return "collinear_mixed";
    }
    if (q_peak >= 0.52 && coplanarity >= 0.72) return "modulated";
    if (q_peak >= 0.32) return "noncollinear";
    return "disordered";
}

py::tuple element_magnetic_evidence(
    py::array_t<float, py::array::c_style | py::array::forcecast> positions_array,
    py::array_t<float, py::array::c_style | py::array::forcecast> cell_array,
    py::array_t<bool, py::array::c_style | py::array::forcecast> pbc_array,
    py::array_t<float, py::array::c_style | py::array::forcecast> spins_array,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> atomic_numbers_array,
    const int requested_neighbors,
    const int q_max
) {
    if (positions_array.ndim() != 2 || positions_array.shape(1) != 3 ||
        spins_array.ndim() != 2 || spins_array.shape(1) != 3 ||
        positions_array.shape(0) != spins_array.shape(0) ||
        atomic_numbers_array.ndim() != 1 ||
        atomic_numbers_array.shape(0) != positions_array.shape(0) ||
        cell_array.ndim() != 2 || cell_array.shape(0) != 3 || cell_array.shape(1) != 3 ||
        pbc_array.ndim() != 1 || pbc_array.shape(0) != 3) {
        throw py::value_error(
            "positions, spins, atomic_numbers, cell, and pbc must have shapes "
            "(N,3), (N,3), (N,), (3,3), and (3,)"
        );
    }
    if (requested_neighbors <= 0 || q_max <= 0) {
        throw py::value_error("neighbors and q_max must be positive");
    }
    const std::int64_t atom_count = static_cast<std::int64_t>(positions_array.shape(0));
    const float* spins = spins_array.data();
    const std::int16_t* atomic_numbers = atomic_numbers_array.data();
    const bool* pbc = pbc_array.data();
    std::vector<ElementRow> element_rows;
    std::vector<PairRow> pair_rows;
    {
    py::gil_scoped_release release;
    std::map<std::int16_t, std::vector<std::int64_t>> atoms_by_element;
    std::vector<double> magnitudes(static_cast<std::size_t>(atom_count), 0.0);
    std::vector<std::array<double, 3>> unit_spins(static_cast<std::size_t>(atom_count));
    for (std::int64_t atom = 0; atom < atom_count; ++atom) {
        atoms_by_element[atomic_numbers[atom]].push_back(atom);
        const double x = spins[atom * 3];
        const double y = spins[atom * 3 + 1];
        const double z = spins[atom * 3 + 2];
        const double magnitude = std::sqrt(x * x + y * y + z * z);
        magnitudes[static_cast<std::size_t>(atom)] = magnitude;
        if (magnitude > kMomentEps) {
            unit_spins[static_cast<std::size_t>(atom)] = {{
                x / magnitude, y / magnitude, z / magnitude
            }};
        }
    }

    const auto fractional = compute_fractional_positions(
        positions_array.data(), atom_count, cell_array.data(), pbc);

    neptrainkit::native::PeriodicNeighborSearch<float>::NeighborRows neighbors;
    if (atom_count > 1) {
        const neptrainkit::native::PeriodicNeighborSearch<float> search(
            positions_array.data(), atom_count, cell_array.data(), pbc_array.data());
        neighbors = search.query_knn(std::min<int>(requested_neighbors, atom_count - 1));
    } else {
        neighbors.resize(static_cast<std::size_t>(atom_count));
    }

    for (const auto& entry : atoms_by_element) {
        const std::int16_t atomic_number = entry.first;
        const auto& atoms = entry.second;
        std::int64_t active_count = 0;
        double total_magnitude = 0.0;
        std::array<double, 3> net{{0.0, 0.0, 0.0}};
        std::array<double, 9> orientation{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
        for (const std::int64_t atom : atoms) {
            const double magnitude = magnitudes[static_cast<std::size_t>(atom)];
            total_magnitude += magnitude;
            net[0] += spins[atom * 3];
            net[1] += spins[atom * 3 + 1];
            net[2] += spins[atom * 3 + 2];
            if (magnitude <= kMomentEps) continue;
            ++active_count;
            const auto& unit = unit_spins[static_cast<std::size_t>(atom)];
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    orientation[row * 3 + column] += unit[row] * unit[column];
                }
            }
        }
        const double mean_magnitude = atoms.empty() ? 0.0 : total_magnitude / atoms.size();
        const double net_ratio = total_magnitude > kMomentEps
            ? std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]) / total_magnitude
            : 0.0;
        double collinearity = 0.0;
        double coplanarity = 0.0;
        if (active_count > 0) {
            for (double& value : orientation) value /= active_count;
            const auto eigenvalues = symmetric_eigenvalues(orientation);
            collinearity = std::max(0.0, std::min(1.0, eigenvalues[2]));
            coplanarity = std::max(0.0, std::min(1.0, 1.0 - 3.0 * eigenvalues[0]));
        }

        double intra_correlation = 0.0;
        std::int64_t intra_pair_count = 0;
        for (const std::int64_t atom : atoms) {
            if (magnitudes[static_cast<std::size_t>(atom)] <= kMomentEps) continue;
            const auto& left = unit_spins[static_cast<std::size_t>(atom)];
            for (const auto& neighbor : neighbors[static_cast<std::size_t>(atom)]) {
                const std::int64_t source = neighbor.source;
                if (source < 0 || source == atom || atomic_numbers[source] != atomic_number ||
                    magnitudes[static_cast<std::size_t>(source)] <= kMomentEps) continue;
                const auto& right = unit_spins[static_cast<std::size_t>(source)];
                intra_correlation += std::max(-1.0, std::min(1.0,
                    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]));
                ++intra_pair_count;
            }
        }
        if (intra_pair_count > 0) intra_correlation /= intra_pair_count;

        const auto q_result = compute_q_peak(
            atoms, fractional, spins, magnitudes, active_count,
            total_magnitude, pbc, q_max);
        const double q_peak = q_result.first;
        const std::array<int, 3> q_vector = q_result.second;
        const std::string label = classify_element_order(
            active_count, net_ratio, collinearity, coplanarity, q_peak,
            intra_correlation, intra_pair_count);
        ElementRow row;
        row.atomic_number = atomic_number;
        row.atom_count = static_cast<std::int64_t>(atoms.size());
        row.active_count = active_count;
        row.mean_magnitude = mean_magnitude;
        row.net_ratio = net_ratio;
        row.collinearity = collinearity;
        row.intra_correlation = intra_correlation;
        row.intra_pair_count = intra_pair_count;
        row.q_peak = q_peak;
        row.q_vector = q_vector;
        row.label = label;
        element_rows.push_back(row);
    }

    struct PairAccumulator {
        std::int64_t count = 0;
        double correlation = 0.0;
    };
    std::map<std::pair<std::int16_t, std::int16_t>, PairAccumulator> pair_accumulators;
    for (std::int64_t atom = 0; atom < atom_count; ++atom) {
        if (magnitudes[static_cast<std::size_t>(atom)] <= kMomentEps) continue;
        const auto& left = unit_spins[static_cast<std::size_t>(atom)];
        for (const auto& neighbor : neighbors[static_cast<std::size_t>(atom)]) {
            const std::int64_t source = neighbor.source;
            if (source < 0 || source == atom || atomic_numbers[source] == atomic_numbers[atom] ||
                magnitudes[static_cast<std::size_t>(source)] <= kMomentEps) continue;
            const auto key = std::minmax(atomic_numbers[atom], atomic_numbers[source]);
            auto& accumulator = pair_accumulators[{key.first, key.second}];
            const auto& right = unit_spins[static_cast<std::size_t>(source)];
            accumulator.correlation += std::max(-1.0, std::min(1.0,
                left[0] * right[0] + left[1] * right[1] + left[2] * right[2]));
            ++accumulator.count;
        }
    }
    for (const auto& entry : pair_accumulators) {
        const double correlation = entry.second.count > 0
            ? entry.second.correlation / entry.second.count : 0.0;
        const std::string label = correlation >= 0.50
            ? "parallel" : correlation <= -0.50 ? "antiparallel" : "mixed";
        PairRow row;
        row.atomic_number_a = entry.first.first;
        row.atomic_number_b = entry.first.second;
        row.pair_count = entry.second.count;
        row.correlation = correlation;
        row.label = label;
        pair_rows.push_back(row);
    }
    }
    py::list python_element_rows;
    for (const auto& row : element_rows) {
        python_element_rows.append(py::make_tuple(
            row.atomic_number, row.atom_count, row.active_count,
            row.mean_magnitude, row.net_ratio, row.collinearity,
            row.intra_correlation, row.intra_pair_count, row.q_peak,
            row.q_vector[0], row.q_vector[1], row.q_vector[2], row.label));
    }
    py::list python_pair_rows;
    for (const auto& row : pair_rows) {
        python_pair_rows.append(py::make_tuple(
            row.atomic_number_a, row.atomic_number_b, row.pair_count,
            row.correlation, row.label));
    }
    return py::make_tuple(python_element_rows, python_pair_rows);
}

struct ShellSummaryRow {
    int shell = 0;
    double mean_coordination = 0.0;
    double mean_distance = 0.0;
    double min_distance = 0.0;
    double max_distance = 0.0;
};

struct ChemicalSroRow {
    int shell = 0;
    std::int16_t atomic_number_a = 0;
    std::int16_t atomic_number_b = 0;
    std::int64_t center_count = 0;
    double mean_coordination = 0.0;
    std::int64_t contact_count = 0;
    double pair_probability = 0.0;
    double concentration_b = 0.0;
    double alpha = 0.0;
    double mean_distance = 0.0;
};

struct MagneticSroRow {
    int shell = 0;
    std::int16_t atomic_number_a = 0;
    std::int16_t atomic_number_b = 0;
    std::int64_t pair_count = 0;
    double correlation = 0.0;
    double parallel_fraction = 0.0;
    double antiparallel_fraction = 0.0;
    double mean_chirality = 0.0;
    std::string coupling_label;
};

struct ChemMagCouplingRow {
    std::int16_t atomic_number = 0;
    std::int64_t unlike_neighbor_count = 0;
    std::int16_t dominant_ligand_z = 0;
    std::int64_t atom_count = 0;
    double mean_coordination = 0.0;
    double mean_moment = 0.0;
    double moment_std = 0.0;
    std::int64_t local_pair_count = 0;
    double mean_local_correlation = 0.0;
};

py::dict analyze_shell_sro_and_magnetism(
    py::array_t<float, py::array::c_style | py::array::forcecast> positions_array,
    py::array_t<float, py::array::c_style | py::array::forcecast> cell_array,
    py::array_t<bool, py::array::c_style | py::array::forcecast> pbc_array,
    py::object spins_obj,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> atomic_numbers_array,
    const int max_shells,
    const double shell_gap_ratio,
    const int q_max
) {
    if (positions_array.ndim() != 2 || positions_array.shape(1) != 3 ||
        atomic_numbers_array.ndim() != 1 ||
        atomic_numbers_array.shape(0) != positions_array.shape(0) ||
        cell_array.ndim() != 2 || cell_array.shape(0) != 3 || cell_array.shape(1) != 3 ||
        pbc_array.ndim() != 1 || pbc_array.shape(0) != 3) {
        throw py::value_error(
            "positions, atomic_numbers, cell, and pbc must have shapes "
            "(N,3), (N,), (3,3), and (3,)"
        );
    }
    if (max_shells <= 0) {
        throw py::value_error("max_shells must be positive");
    }
    if (!std::isfinite(shell_gap_ratio) || shell_gap_ratio <= 1.0) {
        throw py::value_error("shell_gap_ratio must be finite and greater than 1.0");
    }
    if (q_max <= 0) {
        throw py::value_error("q_max must be positive");
    }

    const std::int64_t atom_count = static_cast<std::int64_t>(positions_array.shape(0));
    const float* positions = positions_array.data();
    const float* cell = cell_array.data();
    const bool* pbc = pbc_array.data();
    const std::int16_t* atomic_numbers = atomic_numbers_array.data();

    for (py::ssize_t idx = 0; idx < positions_array.size(); ++idx) {
        if (!std::isfinite(positions[idx])) {
            throw py::value_error("positions must contain only finite values");
        }
    }
    for (py::ssize_t idx = 0; idx < cell_array.size(); ++idx) {
        if (!std::isfinite(cell[idx])) {
            throw py::value_error("cell must contain only finite values");
        }
    }

    bool has_spins = false;
    py::array_t<float, py::array::c_style | py::array::forcecast> spins_array;
    const float* spins = nullptr;
    if (!spins_obj.is_none()) {
        spins_array = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(spins_obj);
        if (!spins_array) {
            throw py::value_error("spins must be None or a numeric array");
        }
        if (spins_array.size() > 0) {
            if (spins_array.ndim() != 2 || spins_array.shape(1) != 3 ||
                spins_array.shape(0) != atom_count) {
                throw py::value_error("spins must have shape (N,3) matching positions");
            }
            spins = spins_array.data();
            for (py::ssize_t idx = 0; idx < spins_array.size(); ++idx) {
                if (!std::isfinite(spins[idx])) {
                    throw py::value_error("spins must contain only finite values");
                }
            }
            has_spins = true;
        }
    }

    std::vector<ShellSummaryRow> shell_summary_rows;
    std::vector<ChemicalSroRow> chemical_sro_rows;
    std::vector<MagneticSroRow> magnetic_sro_rows;
    std::vector<ChemMagCouplingRow> coupling_rows;
    MagneticOrderResult global_result;
    std::vector<ElementRow> element_rows;
    std::vector<PairRow> pair_rows;

    {
    py::gil_scoped_release release;

    std::map<std::int16_t, std::vector<std::int64_t>> atoms_by_element;
    for (std::int64_t atom = 0; atom < atom_count; ++atom) {
        atoms_by_element[atomic_numbers[atom]].push_back(atom);
    }

    std::vector<double> magnitudes(static_cast<std::size_t>(atom_count), 0.0);
    std::vector<std::array<double, 3>> unit_spins(static_cast<std::size_t>(atom_count));
    std::map<std::int16_t, std::int64_t> element_active_counts;
    std::int64_t global_active_count = 0;
    double global_total_magnitude = 0.0;
    double global_sum_sq_magnitude = 0.0;
    std::array<double, 3> global_net{{0.0, 0.0, 0.0}};
    std::array<double, 9> global_orientation{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};

    if (has_spins) {
        for (std::int64_t atom = 0; atom < atom_count; ++atom) {
            const double x = static_cast<double>(spins[atom * 3]);
            const double y = static_cast<double>(spins[atom * 3 + 1]);
            const double z = static_cast<double>(spins[atom * 3 + 2]);
            const double magnitude = std::sqrt(x * x + y * y + z * z);
            magnitudes[static_cast<std::size_t>(atom)] = magnitude;
            global_total_magnitude += magnitude;
            global_sum_sq_magnitude += magnitude * magnitude;
            global_net[0] += x;
            global_net[1] += y;
            global_net[2] += z;
            if (magnitude <= kMomentEps) continue;
            ++global_active_count;
            ++element_active_counts[atomic_numbers[atom]];
            auto& unit = unit_spins[static_cast<std::size_t>(atom)];
            unit = {{x / magnitude, y / magnitude, z / magnitude}};
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    global_orientation[row * 3 + column] += unit[row] * unit[column];
                }
            }
        }
    }

    const bool any_pbc = pbc[0] || pbc[1] || pbc[2];
    neptrainkit::native::PeriodicNeighborSearch<float>::NeighborRows neighbors;
    if (atom_count > 1 || (atom_count == 1 && any_pbc)) {
        const int base_fetch = std::min(256, std::max(24, max_shells * 20));
        const int k_fetch = any_pbc
            ? base_fetch
            : std::min<int>(base_fetch, static_cast<int>(atom_count - 1));
        if (k_fetch > 0) {
            const neptrainkit::native::PeriodicNeighborSearch<float> search(
                positions, atom_count, cell, pbc);
            neighbors = search.query_knn(k_fetch, /*complete_shell=*/true);
        } else {
            neighbors.resize(static_cast<std::size_t>(atom_count));
        }
    } else {
        neighbors.resize(static_cast<std::size_t>(atom_count));
    }

    // Single inverse_cell & fractional position conversion when spins & PBC exist.
    std::vector<std::array<double, 3>> fractional;
    if (has_spins && any_pbc && atom_count > 0) {
        fractional = compute_fractional_positions(positions, atom_count, cell, pbc);
    }

    struct ShellAgg {
        std::int64_t center_count = 0;
        std::int64_t total_neighbors = 0;
        double sum_distance = 0.0;
        double min_distance = std::numeric_limits<double>::max();
        double max_distance = 0.0;
    };
    std::vector<ShellAgg> shell_aggs(static_cast<std::size_t>(max_shells));

    struct ChemCenterAgg {
        std::int64_t center_count = 0;
        std::int64_t total_neighbors = 0;
        double sum_distance = 0.0;
    };
    struct ChemContactAgg {
        std::int64_t contact_count = 0;
        double sum_distance = 0.0;
    };
    std::map<std::pair<int, std::int16_t>, ChemCenterAgg> chem_centers;
    std::map<std::tuple<int, std::int16_t, std::int16_t>, ChemContactAgg> chem_contacts;

    struct MagPairAgg {
        std::int64_t pair_count = 0;
        double sum_dot = 0.0;
        std::int64_t parallel_count = 0;
        std::int64_t antiparallel_count = 0;
        double sum_chirality = 0.0;
    };
    std::map<std::tuple<int, std::int16_t, std::int16_t>, MagPairAgg> mag_pairs;

    struct CouplingAgg {
        std::int64_t atom_count = 0;
        std::int64_t total_coordination = 0;
        double sum_moment = 0.0;
        double sum_moment_sq = 0.0;
        std::int64_t local_pair_count = 0;
        double sum_local_corr = 0.0;
    };
    std::map<std::tuple<std::int16_t, std::int64_t, std::int16_t>, CouplingAgg> coupling_aggs;

    double global_neighbor_corr = 0.0;
    double global_neighbor_abs_corr = 0.0;
    std::int64_t global_parallel_count = 0;
    std::int64_t global_antiparallel_count = 0;
    std::int64_t global_pair_count = 0;

    struct SroWorkerAccum {
        std::vector<ShellAgg> shell_aggs;
        std::map<std::pair<int, std::int16_t>, ChemCenterAgg> chem_centers;
        std::map<std::tuple<int, std::int16_t, std::int16_t>, ChemContactAgg> chem_contacts;
        std::map<std::tuple<int, std::int16_t, std::int16_t>, MagPairAgg> mag_pairs;
        std::map<std::tuple<std::int16_t, std::int64_t, std::int16_t>, CouplingAgg> coupling_aggs;
        double global_neighbor_corr = 0.0;
        double global_neighbor_abs_corr = 0.0;
        std::int64_t global_parallel_count = 0;
        std::int64_t global_antiparallel_count = 0;
        std::int64_t global_pair_count = 0;

        explicit SroWorkerAccum(int max_s)
            : shell_aggs(static_cast<std::size_t>(max_s)) {}
    };

    const std::size_t total_atom_count = static_cast<std::size_t>(atom_count);
    const int sro_workers = neptrainkit::native::resolve_worker_count(total_atom_count, 0, 256);
    std::vector<SroWorkerAccum> worker_accums;
    worker_accums.reserve(static_cast<std::size_t>(sro_workers));
    for (int w = 0; w < sro_workers; ++w) {
        worker_accums.emplace_back(max_shells);
    }

    // Single pass over all atoms and their geometric shells.
    neptrainkit::native::parallel_for_chunks(
        total_atom_count,
        sro_workers,
        [&](std::size_t begin_atom, std::size_t end_atom, int worker) {
            auto& acc = worker_accums[static_cast<std::size_t>(worker)];
            for (std::size_t atom_idx = begin_atom; atom_idx < end_atom; ++atom_idx) {
                const std::int64_t atom = static_cast<std::int64_t>(atom_idx);
                const auto& row = neighbors[atom_idx];
                if (row.empty()) continue;
                const auto shells = split_neighbor_shells(row, max_shells, shell_gap_ratio);
                const std::int16_t z_i = atomic_numbers[atom];
                const bool active_i = has_spins && magnitudes[atom_idx] > kMomentEps;
                const auto& u_i = unit_spins[atom_idx];

                for (std::size_t s_idx = 0; s_idx < shells.size(); ++s_idx) {
                    const int shell = static_cast<int>(s_idx) + 1;
                    const ShellSlice& slice = shells[s_idx];
                    const std::int64_t z_shell = static_cast<std::int64_t>(slice.end - slice.begin);
                    if (z_shell <= 0) continue;

                    auto& s_agg = acc.shell_aggs[s_idx];
                    s_agg.center_count += 1;
                    s_agg.total_neighbors += z_shell;

                    auto& c_center = acc.chem_centers[{shell, z_i}];
                    c_center.center_count += 1;
                    c_center.total_neighbors += z_shell;

                    std::map<std::int16_t, std::int64_t> unlike_counts;
                    std::int64_t unlike_total = 0;
                    std::int64_t local_active_pairs = 0;
                    double local_corr_sum = 0.0;

                    for (std::size_t nb_idx = slice.begin; nb_idx < slice.end; ++nb_idx) {
                        const auto& nb = row[nb_idx];
                        const double dist = static_cast<double>(nb.distance);
                        s_agg.sum_distance += dist;
                        if (dist < s_agg.min_distance) s_agg.min_distance = dist;
                        if (dist > s_agg.max_distance) s_agg.max_distance = dist;
                        c_center.sum_distance += dist;

                        const std::int64_t source = nb.source;
                        if (source < 0 || source >= atom_count) continue;
                        const std::int16_t z_j = atomic_numbers[source];

                        auto& c_contact = acc.chem_contacts[std::make_tuple(shell, z_i, z_j)];
                        c_contact.contact_count += 1;
                        c_contact.sum_distance += dist;

                        if (shell == 1 && z_j != z_i) {
                            unlike_counts[z_j] += 1;
                            unlike_total += 1;
                        }

                        if (active_i && magnitudes[static_cast<std::size_t>(source)] > kMomentEps) {
                            const auto& u_j = unit_spins[static_cast<std::size_t>(source)];
                            const double dot = std::max(-1.0, std::min(1.0,
                                u_i[0] * u_j[0] + u_i[1] * u_j[1] + u_i[2] * u_j[2]));
                            const double cx = u_i[1] * u_j[2] - u_i[2] * u_j[1];
                            const double cy = u_i[2] * u_j[0] - u_i[0] * u_j[2];
                            const double cz = u_i[0] * u_j[1] - u_i[1] * u_j[0];
                            const double chirality = std::min(1.0, std::sqrt(cx * cx + cy * cy + cz * cz));

                            const auto pair_z = std::minmax(z_i, z_j);
                            auto& m_agg = acc.mag_pairs[std::make_tuple(shell, pair_z.first, pair_z.second)];
                            m_agg.pair_count += 1;
                            m_agg.sum_dot += dot;
                            m_agg.parallel_count += (dot >= 0.80) ? 1 : 0;
                            m_agg.antiparallel_count += (dot <= -0.80) ? 1 : 0;
                            m_agg.sum_chirality += chirality;

                            if (shell == 1) {
                                acc.global_neighbor_corr += dot;
                                acc.global_neighbor_abs_corr += std::abs(dot);
                                acc.global_parallel_count += (dot >= 0.80) ? 1 : 0;
                                acc.global_antiparallel_count += (dot <= -0.80) ? 1 : 0;
                                acc.global_pair_count += 1;

                                local_corr_sum += dot;
                                local_active_pairs += 1;
                            }
                        }
                    }

                    if (shell == 1 && has_spins) {
                        const auto active_it = element_active_counts.find(z_i);
                        if (active_it != element_active_counts.end() && active_it->second > 0) {
                            std::int16_t dominant_ligand = 0;
                            std::int64_t best_count = 0;
                            for (const auto& entry : unlike_counts) {
                                if (entry.second > best_count) {
                                    best_count = entry.second;
                                    dominant_ligand = entry.first;
                                }
                            }
                            auto& c_bin = acc.coupling_aggs[std::make_tuple(z_i, unlike_total, dominant_ligand)];
                            const double mag = magnitudes[atom_idx];
                            c_bin.atom_count += 1;
                            c_bin.total_coordination += z_shell;
                            c_bin.sum_moment += mag;
                            c_bin.sum_moment_sq += mag * mag;
                            c_bin.local_pair_count += local_active_pairs;
                            c_bin.sum_local_corr += local_corr_sum;
                        }
                    }
                }
            }
        },
        256
    );

    // Deterministically merge worker accumulators in worker order.
    auto& merged = worker_accums[0];
    for (int w = 1; w < sro_workers; ++w) {
        const auto& src = worker_accums[static_cast<std::size_t>(w)];
        for (int s_idx = 0; s_idx < max_shells; ++s_idx) {
            auto& dst_s = merged.shell_aggs[static_cast<std::size_t>(s_idx)];
            const auto& src_s = src.shell_aggs[static_cast<std::size_t>(s_idx)];
            dst_s.center_count += src_s.center_count;
            dst_s.total_neighbors += src_s.total_neighbors;
            dst_s.sum_distance += src_s.sum_distance;
            if (src_s.min_distance < dst_s.min_distance) dst_s.min_distance = src_s.min_distance;
            if (src_s.max_distance > dst_s.max_distance) dst_s.max_distance = src_s.max_distance;
        }
        for (const auto& entry : src.chem_centers) {
            auto& dst_c = merged.chem_centers[entry.first];
            dst_c.center_count += entry.second.center_count;
            dst_c.total_neighbors += entry.second.total_neighbors;
            dst_c.sum_distance += entry.second.sum_distance;
        }
        for (const auto& entry : src.chem_contacts) {
            auto& dst_c = merged.chem_contacts[entry.first];
            dst_c.contact_count += entry.second.contact_count;
            dst_c.sum_distance += entry.second.sum_distance;
        }
        for (const auto& entry : src.mag_pairs) {
            auto& dst_m = merged.mag_pairs[entry.first];
            dst_m.pair_count += entry.second.pair_count;
            dst_m.sum_dot += entry.second.sum_dot;
            dst_m.parallel_count += entry.second.parallel_count;
            dst_m.antiparallel_count += entry.second.antiparallel_count;
            dst_m.sum_chirality += entry.second.sum_chirality;
        }
        for (const auto& entry : src.coupling_aggs) {
            auto& dst_b = merged.coupling_aggs[entry.first];
            dst_b.atom_count += entry.second.atom_count;
            dst_b.total_coordination += entry.second.total_coordination;
            dst_b.sum_moment += entry.second.sum_moment;
            dst_b.sum_moment_sq += entry.second.sum_moment_sq;
            dst_b.local_pair_count += entry.second.local_pair_count;
            dst_b.sum_local_corr += entry.second.sum_local_corr;
        }
        merged.global_neighbor_corr += src.global_neighbor_corr;
        merged.global_neighbor_abs_corr += src.global_neighbor_abs_corr;
        merged.global_parallel_count += src.global_parallel_count;
        merged.global_antiparallel_count += src.global_antiparallel_count;
        merged.global_pair_count += src.global_pair_count;
    }

    shell_aggs = std::move(merged.shell_aggs);
    chem_centers = std::move(merged.chem_centers);
    chem_contacts = std::move(merged.chem_contacts);
    mag_pairs = std::move(merged.mag_pairs);
    coupling_aggs = std::move(merged.coupling_aggs);
    global_neighbor_corr = merged.global_neighbor_corr;
    global_neighbor_abs_corr = merged.global_neighbor_abs_corr;
    global_parallel_count = merged.global_parallel_count;
    global_antiparallel_count = merged.global_antiparallel_count;
    global_pair_count = merged.global_pair_count;

    // Build shell_summary_rows.
    for (int s_idx = 0; s_idx < max_shells; ++s_idx) {
        const auto& agg = shell_aggs[static_cast<std::size_t>(s_idx)];
        if (agg.center_count <= 0 || agg.total_neighbors <= 0) continue;
        ShellSummaryRow row;
        row.shell = s_idx + 1;
        row.mean_coordination =
            static_cast<double>(agg.total_neighbors) / static_cast<double>(agg.center_count);
        row.mean_distance = agg.sum_distance / static_cast<double>(agg.total_neighbors);
        row.min_distance = agg.min_distance;
        row.max_distance = agg.max_distance;
        shell_summary_rows.push_back(row);
    }

    // Build chemical_sro_rows for every ordered element pair (A, B) present in the structure.
    std::map<std::int16_t, double> concentrations;
    if (atom_count > 0) {
        for (const auto& entry : atoms_by_element) {
            concentrations[entry.first] =
                static_cast<double>(entry.second.size()) / static_cast<double>(atom_count);
        }
    }
    for (const auto& center_entry : chem_centers) {
        const int shell = center_entry.first.first;
        const std::int16_t z_a = center_entry.first.second;
        const auto& c_center = center_entry.second;
        if (c_center.center_count <= 0 || c_center.total_neighbors <= 0) continue;
        const double mean_coord =
            static_cast<double>(c_center.total_neighbors) / static_cast<double>(c_center.center_count);
        const double shell_mean_dist =
            c_center.sum_distance / static_cast<double>(c_center.total_neighbors);

        for (const auto& elem_entry : atoms_by_element) {
            const std::int16_t z_b = elem_entry.first;
            const double c_b = concentrations[z_b];
            const auto contact_it = chem_contacts.find(std::make_tuple(shell, z_a, z_b));
            const std::int64_t contact_count =
                contact_it != chem_contacts.end() ? contact_it->second.contact_count : 0;
            const double pair_prob =
                static_cast<double>(contact_count) / static_cast<double>(c_center.total_neighbors);
            const double alpha = c_b > 1.0e-12 ? (1.0 - pair_prob / c_b) : 0.0;
            const double mean_dist = contact_count > 0
                ? contact_it->second.sum_distance / static_cast<double>(contact_count)
                : shell_mean_dist;

            ChemicalSroRow row;
            row.shell = shell;
            row.atomic_number_a = z_a;
            row.atomic_number_b = z_b;
            row.center_count = c_center.center_count;
            row.mean_coordination = mean_coord;
            row.contact_count = contact_count;
            row.pair_probability = pair_prob;
            row.concentration_b = c_b;
            row.alpha = alpha;
            row.mean_distance = mean_dist;
            chemical_sro_rows.push_back(row);
        }
    }

    if (has_spins) {
        // Build magnetic_sro_rows.
        for (const auto& entry : mag_pairs) {
            const auto& agg = entry.second;
            if (agg.pair_count <= 0) continue;
            const double denom = static_cast<double>(agg.pair_count);
            const double corr = agg.sum_dot / denom;
            MagneticSroRow row;
            row.shell = std::get<0>(entry.first);
            row.atomic_number_a = std::get<1>(entry.first);
            row.atomic_number_b = std::get<2>(entry.first);
            row.pair_count = agg.pair_count;
            row.correlation = corr;
            row.parallel_fraction = static_cast<double>(agg.parallel_count) / denom;
            row.antiparallel_fraction = static_cast<double>(agg.antiparallel_count) / denom;
            row.mean_chirality = agg.sum_chirality / denom;
            row.coupling_label = coupling_label_from_correlation(corr);
            magnetic_sro_rows.push_back(row);
        }

        // Build chem_mag_coupling_rows.
        for (const auto& entry : coupling_aggs) {
            const auto& agg = entry.second;
            if (agg.atom_count <= 0) continue;
            const double count_d = static_cast<double>(agg.atom_count);
            const double mean_m = agg.sum_moment / count_d;
            const double var_m = std::max(0.0, agg.sum_moment_sq / count_d - mean_m * mean_m);
            ChemMagCouplingRow row;
            row.atomic_number = std::get<0>(entry.first);
            row.unlike_neighbor_count = std::get<1>(entry.first);
            row.dominant_ligand_z = std::get<2>(entry.first);
            row.atom_count = agg.atom_count;
            row.mean_coordination = static_cast<double>(agg.total_coordination) / count_d;
            row.mean_moment = mean_m;
            row.moment_std = std::sqrt(var_m);
            row.local_pair_count = agg.local_pair_count;
            row.mean_local_correlation = agg.local_pair_count > 0
                ? agg.sum_local_corr / static_cast<double>(agg.local_pair_count)
                : 0.0;
            coupling_rows.push_back(row);
        }

        // Global magnetism summary (using shell-1 correlations + corrected S(q)).
        const double mean_magnitude = atom_count > 0
            ? global_total_magnitude / static_cast<double>(atom_count)
            : 0.0;
        const double variance = atom_count > 0
            ? std::max(0.0, global_sum_sq_magnitude / static_cast<double>(atom_count) - mean_magnitude * mean_magnitude)
            : 0.0;
        const double net_ratio = global_total_magnitude > kMomentEps
            ? std::sqrt(global_net[0] * global_net[0] + global_net[1] * global_net[1] + global_net[2] * global_net[2]) / global_total_magnitude
            : 0.0;
        double collinearity = 0.0;
        double coplanarity = 0.0;
        if (global_active_count > 0) {
            for (double& value : global_orientation) value /= static_cast<double>(global_active_count);
            const auto eigenvalues = symmetric_eigenvalues(global_orientation);
            collinearity = std::max(0.0, std::min(1.0, eigenvalues[2]));
            coplanarity = std::max(0.0, std::min(1.0, 1.0 - 3.0 * eigenvalues[0]));
        }
        const double neighbor_correlation = global_pair_count > 0
            ? global_neighbor_corr / static_cast<double>(global_pair_count) : 0.0;
        const double neighbor_abs_correlation = global_pair_count > 0
            ? global_neighbor_abs_corr / static_cast<double>(global_pair_count) : 0.0;
        const double parallel_fraction = global_pair_count > 0
            ? static_cast<double>(global_parallel_count) / static_cast<double>(global_pair_count) : 0.0;
        const double antiparallel_fraction = global_pair_count > 0
            ? static_cast<double>(global_antiparallel_count) / static_cast<double>(global_pair_count) : 0.0;

        std::vector<std::int64_t> all_atoms(static_cast<std::size_t>(atom_count));
        for (std::int64_t atom = 0; atom < atom_count; ++atom) {
            all_atoms[static_cast<std::size_t>(atom)] = atom;
        }
        const auto q_global = compute_q_peak(
            all_atoms, fractional, spins, magnitudes, global_active_count,
            global_total_magnitude, pbc, q_max);
        const auto classification = classify_order(
            global_active_count, net_ratio, collinearity, coplanarity,
            neighbor_correlation, antiparallel_fraction, q_global.first);
        global_result.active_count = global_active_count;
        global_result.mean_magnitude = mean_magnitude;
        global_result.moment_std = std::sqrt(variance);
        global_result.net_ratio = net_ratio;
        global_result.collinearity = collinearity;
        global_result.coplanarity = coplanarity;
        global_result.neighbor_correlation = neighbor_correlation;
        global_result.neighbor_abs_correlation = neighbor_abs_correlation;
        global_result.parallel_fraction = parallel_fraction;
        global_result.antiparallel_fraction = antiparallel_fraction;
        global_result.q_peak = q_global.first;
        global_result.q_vector = q_global.second;
        global_result.order_label = classification.first;
        global_result.confidence_state = classification.second;

        // Per-element magnetism reusing shell magnetic SRO accumulators.
        for (const auto& entry : atoms_by_element) {
            const std::int16_t atomic_number = entry.first;
            const auto& atoms = entry.second;
            std::int64_t active_count = 0;
            double total_magnitude = 0.0;
            std::array<double, 3> net{{0.0, 0.0, 0.0}};
            std::array<double, 9> orientation{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
            for (const std::int64_t atom : atoms) {
                const double magnitude = magnitudes[static_cast<std::size_t>(atom)];
                total_magnitude += magnitude;
                net[0] += spins[atom * 3];
                net[1] += spins[atom * 3 + 1];
                net[2] += spins[atom * 3 + 2];
                if (magnitude <= kMomentEps) continue;
                ++active_count;
                const auto& unit = unit_spins[static_cast<std::size_t>(atom)];
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 3; ++column) {
                        orientation[row * 3 + column] += unit[row] * unit[column];
                    }
                }
            }
            const double elem_mean_mag = atoms.empty() ? 0.0 : total_magnitude / static_cast<double>(atoms.size());
            const double elem_net_ratio = total_magnitude > kMomentEps
                ? std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]) / total_magnitude
                : 0.0;
            double elem_collinearity = 0.0;
            double elem_coplanarity = 0.0;
            if (active_count > 0) {
                for (double& value : orientation) value /= static_cast<double>(active_count);
                const auto eigenvalues = symmetric_eigenvalues(orientation);
                elem_collinearity = std::max(0.0, std::min(1.0, eigenvalues[2]));
                elem_coplanarity = std::max(0.0, std::min(1.0, 1.0 - 3.0 * eigenvalues[0]));
            }

            // Pick nearest shell that contains active same-element pairs.
            double intra_corr = 0.0;
            std::int64_t intra_pair_count = 0;
            for (int shell = 1; shell <= max_shells; ++shell) {
                const auto found = mag_pairs.find(std::make_tuple(shell, atomic_number, atomic_number));
                if (found != mag_pairs.end() && found->second.pair_count > 0) {
                    intra_pair_count = found->second.pair_count;
                    intra_corr = found->second.sum_dot / static_cast<double>(intra_pair_count);
                    break;
                }
            }

            const auto q_elem = compute_q_peak(
                atoms, fractional, spins, magnitudes, active_count,
                total_magnitude, pbc, q_max);
            ElementRow row;
            row.atomic_number = atomic_number;
            row.atom_count = static_cast<std::int64_t>(atoms.size());
            row.active_count = active_count;
            row.mean_magnitude = elem_mean_mag;
            row.net_ratio = elem_net_ratio;
            row.collinearity = elem_collinearity;
            row.intra_correlation = intra_corr;
            row.intra_pair_count = intra_pair_count;
            row.q_peak = q_elem.first;
            row.q_vector = q_elem.second;
            row.label = classify_element_order(
                active_count, elem_net_ratio, elem_collinearity, elem_coplanarity,
                q_elem.first, intra_corr, intra_pair_count);
            element_rows.push_back(row);
        }

        // Cross-element pair magnetism from nearest shell containing each (Z_a < Z_b).
        std::map<std::pair<std::int16_t, std::int16_t>, MagPairAgg> nearest_cross_pairs;
        for (const auto& entry : mag_pairs) {
            const std::int16_t z_a = std::get<1>(entry.first);
            const std::int16_t z_b = std::get<2>(entry.first);
            if (z_a == z_b || entry.second.pair_count <= 0) continue;
            const auto key = std::make_pair(z_a, z_b);
            if (nearest_cross_pairs.find(key) == nearest_cross_pairs.end()) {
                nearest_cross_pairs[key] = entry.second;
            }
        }
        for (const auto& entry : nearest_cross_pairs) {
            const double corr = entry.second.sum_dot / static_cast<double>(entry.second.pair_count);
            PairRow row;
            row.atomic_number_a = entry.first.first;
            row.atomic_number_b = entry.first.second;
            row.pair_count = entry.second.pair_count;
            row.correlation = corr;
            row.label = coupling_label_from_correlation(corr);
            pair_rows.push_back(row);
        }
    }
    }  // release GIL scope ends

    py::list py_shell_summary;
    for (const auto& row : shell_summary_rows) {
        py_shell_summary.append(py::make_tuple(
            row.shell, row.mean_coordination, row.mean_distance,
            row.min_distance, row.max_distance));
    }

    py::list py_chemical_sro;
    for (const auto& row : chemical_sro_rows) {
        py_chemical_sro.append(py::make_tuple(
            row.shell, row.atomic_number_a, row.atomic_number_b,
            row.center_count, row.mean_coordination, row.contact_count,
            row.pair_probability, row.concentration_b, row.alpha,
            row.mean_distance));
    }

    py::list py_magnetic_sro;
    for (const auto& row : magnetic_sro_rows) {
        py_magnetic_sro.append(py::make_tuple(
            row.shell, row.atomic_number_a, row.atomic_number_b,
            row.pair_count, row.correlation, row.parallel_fraction,
            row.antiparallel_fraction, row.mean_chirality, row.coupling_label));
    }

    py::list py_coupling;
    for (const auto& row : coupling_rows) {
        py_coupling.append(py::make_tuple(
            row.atomic_number, row.unlike_neighbor_count, row.dominant_ligand_z,
            row.atom_count, row.mean_coordination, row.mean_moment,
            row.moment_std, row.local_pair_count, row.mean_local_correlation));
    }

    py::list py_element_rows;
    for (const auto& row : element_rows) {
        py_element_rows.append(py::make_tuple(
            row.atomic_number, row.atom_count, row.active_count,
            row.mean_magnitude, row.net_ratio, row.collinearity,
            row.intra_correlation, row.intra_pair_count, row.q_peak,
            row.q_vector[0], row.q_vector[1], row.q_vector[2], row.label));
    }

    py::list py_pair_rows;
    for (const auto& row : pair_rows) {
        py_pair_rows.append(py::make_tuple(
            row.atomic_number_a, row.atomic_number_b, row.pair_count,
            row.correlation, row.label));
    }

    py::object py_global = py::none();
    if (has_spins) {
        py_global = py::make_tuple(
            global_result.active_count, global_result.mean_magnitude,
            global_result.moment_std, global_result.net_ratio,
            global_result.collinearity, global_result.coplanarity,
            global_result.neighbor_correlation, global_result.neighbor_abs_correlation,
            global_result.parallel_fraction, global_result.antiparallel_fraction,
            global_result.q_peak, global_result.q_vector[0],
            global_result.q_vector[1], global_result.q_vector[2],
            global_result.order_label, global_result.confidence_state);
    }

    py::dict output;
    output["atom_count"] = atom_count;
    output["has_spins"] = has_spins;
    output["max_shells"] = max_shells;
    output["shell_gap_ratio"] = shell_gap_ratio;
    output["shell_summary"] = py_shell_summary;
    output["chemical_sro"] = py_chemical_sro;
    output["magnetic_sro"] = py_magnetic_sro;
    output["chem_mag_coupling"] = py_coupling;
    output["global_magnetism"] = py_global;
    output["element_magnetism"] = py_element_rows;
    output["element_pair_magnetism"] = py_pair_rows;
    return output;
}

}  // namespace

PYBIND11_MODULE(_magnetism, module) {
    module.doc() = "Native magnetic-order and shell-SRO evidence for Training Set Audit";
    module.def(
        "magnetic_order_evidence", &magnetic_order_evidence,
        py::arg("positions"), py::arg("cell"), py::arg("pbc"), py::arg("spins"),
        py::arg("neighbors") = 12, py::arg("q_max") = 3);
    module.def(
        "element_magnetic_evidence", &element_magnetic_evidence,
        py::arg("positions"), py::arg("cell"), py::arg("pbc"), py::arg("spins"),
        py::arg("atomic_numbers"), py::arg("neighbors") = 12, py::arg("q_max") = 3);
    module.def(
        "analyze_shell_sro_and_magnetism", &analyze_shell_sro_and_magnetism,
        py::arg("positions"), py::arg("cell"), py::arg("pbc"),
        py::arg("spins_or_none"), py::arg("atomic_numbers"),
        py::arg("max_shells") = 2, py::arg("shell_gap_ratio") = 1.18,
        py::arg("q_max") = 3);
}
