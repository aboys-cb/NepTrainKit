#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <vector>
#include "neptrainkit/native/parallel.hpp"
#include "neptrainkit/native/periodic_neighbors.hpp"

namespace py = pybind11;

namespace {

constexpr py::ssize_t kFpsParallelStepThreshold = 4096;

// NEPKIT_SAMPLING_THREADS, then OMP_NUM_THREADS, then the hardware count.
int sampling_threads() {
    if (const char* value = std::getenv("NEPKIT_SAMPLING_THREADS")) {
        if (*value) {
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed > 0) return static_cast<int>(std::min<long>(parsed, 256));
        }
    }
    return neptrainkit::native::default_worker_count();
}

template <typename Scalar>
using ContiguousArray = py::array_t<
    Scalar,
    py::array::c_style | py::array::forcecast>;

template <typename Scalar>
std::vector<py::ssize_t> farthest_point_sampling_impl(
    const ContiguousArray<Scalar>& points,
    py::ssize_t requested_samples,
    double min_distance,
    const py::object& selected_data_object) {
    const auto point_view = points.template unchecked<2>();
    const py::ssize_t point_count = point_view.shape(0);
    const py::ssize_t dimensions = point_view.shape(1);
    if (point_count == 0 || requested_samples <= 0) {
        return {};
    }
    requested_samples = std::min(requested_samples, point_count);

    const bool has_warm_start = !selected_data_object.is_none();
    ContiguousArray<Scalar> selected_data;
    if (has_warm_start) {
        selected_data = ContiguousArray<Scalar>::ensure(selected_data_object);
        if (!selected_data) {
            throw py::type_error("selected_data must be a numeric array");
        }
        if (selected_data.ndim() != 2) {
            throw py::value_error("selected_data must be two dimensional");
        }
        if (selected_data.shape(1) != dimensions) {
            throw py::value_error(
                "points and selected_data must have the same feature dimension");
        }
    }

    const Scalar threshold = static_cast<Scalar>(
        min_distance < 0.0 ? 0.0 : min_distance);
    const Scalar threshold_squared = threshold * threshold;
    const Scalar* point_data = points.data();
    const std::size_t n_points = static_cast<std::size_t>(point_count);
    const int threads = sampling_threads();
    const int step_threads = point_count >= kFpsParallelStepThreshold ? threads : 1;
    std::vector<Scalar> nearest_squared(
        n_points,
        std::numeric_limits<Scalar>::infinity());
    std::vector<py::ssize_t> sampled_indices;
    sampled_indices.reserve(static_cast<std::size_t>(requested_samples));

    auto reduce_argmax = [](
        const std::vector<py::ssize_t>& best_idx,
        const std::vector<Scalar>& best_val,
        const std::vector<unsigned char>& has_best
    ) -> std::pair<py::ssize_t, Scalar> {
        py::ssize_t farthest = 0;
        Scalar farthest_squared = -std::numeric_limits<Scalar>::infinity();
        bool initialized = false;
        for (std::size_t w = 0; w < best_idx.size(); ++w) {
            if (!has_best[w]) continue;
            if (!initialized || best_val[w] > farthest_squared) {
                initialized = true;
                farthest_squared = best_val[w];
                farthest = best_idx[w];
            }
        }
        return {farthest, farthest_squared};
    };

    py::ssize_t next_farthest = 0;
    Scalar next_farthest_squared = -std::numeric_limits<Scalar>::infinity();

    if (has_warm_start) {
        const py::ssize_t selected_count = selected_data.shape(0);
        if (selected_count == 0) {
            throw py::value_error("selected_data must contain at least one row");
        }
        const Scalar* selected_ptr = selected_data.data();
        py::gil_scoped_release release;
        const std::size_t work_per_point =
            static_cast<std::size_t>(selected_count) *
            static_cast<std::size_t>(std::max<py::ssize_t>(dimensions, 1));
        const std::size_t warm_min_chunk = std::max<std::size_t>(
            1, 32768 / std::max<std::size_t>(work_per_point, 1)
        );
        const int warm_workers = neptrainkit::native::resolve_worker_count(
            n_points, threads, warm_min_chunk
        );
        std::vector<py::ssize_t> best_idx(static_cast<std::size_t>(warm_workers), 0);
        std::vector<Scalar> best_val(
            static_cast<std::size_t>(warm_workers),
            -std::numeric_limits<Scalar>::infinity()
        );
        std::vector<unsigned char> has_best(static_cast<std::size_t>(warm_workers), 0);

        neptrainkit::native::parallel_for_chunks(
            n_points,
            warm_workers,
            [&](std::size_t begin, std::size_t end, int worker) {
                if (begin >= end) return;
                py::ssize_t local_idx = static_cast<py::ssize_t>(begin);
                Scalar local_val = -std::numeric_limits<Scalar>::infinity();
                for (std::size_t point_idx = begin; point_idx < end; ++point_idx) {
                    const Scalar* row_ptr = point_data + point_idx * static_cast<std::size_t>(dimensions);
                    Scalar best = std::numeric_limits<Scalar>::infinity();
                    for (py::ssize_t center = 0; center < selected_count; ++center) {
                        const Scalar* center_ptr =
                            selected_ptr + static_cast<std::size_t>(center) * static_cast<std::size_t>(dimensions);
                        Scalar distance_squared = Scalar{0};
                        for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                            const Scalar difference = row_ptr[feature] - center_ptr[feature];
                            distance_squared += difference * difference;
                        }
                        if (distance_squared < best) {
                            best = distance_squared;
                        }
                    }
                    nearest_squared[point_idx] = best;
                    if (point_idx == begin || best > local_val) {
                        local_val = best;
                        local_idx = static_cast<py::ssize_t>(point_idx);
                    }
                }
                const std::size_t w = static_cast<std::size_t>(worker);
                best_idx[w] = local_idx;
                best_val[w] = local_val;
                has_best[w] = 1;
            },
            warm_min_chunk
        );
        const auto next = reduce_argmax(best_idx, best_val, has_best);
        next_farthest = next.first;
        next_farthest_squared = next.second;
    } else {
        sampled_indices.push_back(0);
        if (static_cast<py::ssize_t>(sampled_indices.size()) < requested_samples) {
            py::gil_scoped_release release;
            const Scalar* seed_ptr = point_data;
            nearest_squared[0] = -std::numeric_limits<Scalar>::infinity();
            const int init_workers = neptrainkit::native::resolve_worker_count(
                n_points, step_threads, 512
            );
            std::vector<py::ssize_t> best_idx(static_cast<std::size_t>(init_workers), 0);
            std::vector<Scalar> best_val(
                static_cast<std::size_t>(init_workers),
                -std::numeric_limits<Scalar>::infinity()
            );
            std::vector<unsigned char> has_best(static_cast<std::size_t>(init_workers), 0);

            neptrainkit::native::parallel_for_chunks(
                n_points,
                init_workers,
                [&](std::size_t begin, std::size_t end, int worker) {
                    if (begin >= end) return;
                    py::ssize_t local_idx = static_cast<py::ssize_t>(begin);
                    Scalar local_val = -std::numeric_limits<Scalar>::infinity();
                    for (std::size_t point_idx = begin; point_idx < end; ++point_idx) {
                        Scalar value = -std::numeric_limits<Scalar>::infinity();
                        if (point_idx != 0) {
                            const Scalar* row_ptr =
                                point_data + point_idx * static_cast<std::size_t>(dimensions);
                            Scalar distance_squared = Scalar{0};
                            for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                                const Scalar difference = row_ptr[feature] - seed_ptr[feature];
                                distance_squared += difference * difference;
                            }
                            nearest_squared[point_idx] = distance_squared;
                            value = distance_squared;
                        }
                        if (point_idx == begin || value > local_val) {
                            local_val = value;
                            local_idx = static_cast<py::ssize_t>(point_idx);
                        }
                    }
                    const std::size_t w = static_cast<std::size_t>(worker);
                    best_idx[w] = local_idx;
                    best_val[w] = local_val;
                    has_best[w] = 1;
                },
                512
            );
            const auto next = reduce_argmax(best_idx, best_val, has_best);
            next_farthest = next.first;
            next_farthest_squared = next.second;
        }
    }

    {
        py::gil_scoped_release release;
        const int step_workers = neptrainkit::native::resolve_worker_count(
            n_points, step_threads, 512
        );
        std::vector<py::ssize_t> best_idx(static_cast<std::size_t>(step_workers), 0);
        std::vector<Scalar> best_val(
            static_cast<std::size_t>(step_workers),
            -std::numeric_limits<Scalar>::infinity()
        );
        std::vector<unsigned char> has_best(static_cast<std::size_t>(step_workers), 0);

        while (static_cast<py::ssize_t>(sampled_indices.size()) < requested_samples) {
            const py::ssize_t farthest = next_farthest;
            const Scalar farthest_squared = next_farthest_squared;
            if (!std::isfinite(farthest_squared)
                || farthest_squared < threshold_squared) {
                break;
            }

            sampled_indices.push_back(farthest);
            if (static_cast<py::ssize_t>(sampled_indices.size()) >= requested_samples) {
                break;
            }

            const std::size_t farthest_u = static_cast<std::size_t>(farthest);
            nearest_squared[farthest_u] = -std::numeric_limits<Scalar>::infinity();
            const Scalar* center_ptr =
                point_data + farthest_u * static_cast<std::size_t>(dimensions);
            std::fill(has_best.begin(), has_best.end(), 0);

            neptrainkit::native::parallel_for_chunks(
                n_points,
                step_workers,
                [&](std::size_t begin, std::size_t end, int worker) {
                    if (begin >= end) return;
                    py::ssize_t local_idx = static_cast<py::ssize_t>(begin);
                    Scalar local_val = -std::numeric_limits<Scalar>::infinity();
                    for (std::size_t point_idx = begin; point_idx < end; ++point_idx) {
                        Scalar& nearest = nearest_squared[point_idx];
                        if (point_idx != farthest_u) {
                            const Scalar* row_ptr =
                                point_data + point_idx * static_cast<std::size_t>(dimensions);
                            Scalar distance_squared = Scalar{0};
                            for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                                const Scalar difference = row_ptr[feature] - center_ptr[feature];
                                distance_squared += difference * difference;
                            }
                            if (distance_squared < nearest) {
                                nearest = distance_squared;
                            }
                        }
                        if (point_idx == begin || nearest > local_val) {
                            local_val = nearest;
                            local_idx = static_cast<py::ssize_t>(point_idx);
                        }
                    }
                    const std::size_t w = static_cast<std::size_t>(worker);
                    best_idx[w] = local_idx;
                    best_val[w] = local_val;
                    has_best[w] = 1;
                },
                512
            );
            const auto next = reduce_argmax(best_idx, best_val, has_best);
            next_farthest = next.first;
            next_farthest_squared = next.second;
        }
    }
    return sampled_indices;
}

struct CoverageTraceResult {
    std::vector<py::ssize_t> sampled_indices;
    std::vector<double> coverage;
    std::vector<double> radii;
    double initial_coverage = 0.0;
};

template <typename Scalar>
CoverageTraceResult farthest_point_sampling_trace_impl(
    const ContiguousArray<Scalar>& points,
    py::ssize_t requested_samples,
    double target_coverage,
    const py::object& selected_data_object) {
    const auto point_view = points.template unchecked<2>();
    const py::ssize_t point_count = point_view.shape(0);
    const py::ssize_t dimensions = point_view.shape(1);
    CoverageTraceResult result;
    if (point_count == 0 || requested_samples <= 0) {
        return result;
    }
    requested_samples = std::min(requested_samples, point_count);
    if (!(target_coverage > 0.0 && target_coverage <= 1.0)) {
        throw py::value_error("target_coverage must be in (0, 1]");
    }

    const bool has_warm_start = !selected_data_object.is_none();
    ContiguousArray<Scalar> selected_data;
    if (has_warm_start) {
        selected_data = ContiguousArray<Scalar>::ensure(selected_data_object);
        if (!selected_data) {
            throw py::type_error("selected_data must be a numeric array");
        }
        if (selected_data.ndim() != 2) {
            throw py::value_error("selected_data must be two dimensional");
        }
        if (selected_data.shape(1) != dimensions) {
            throw py::value_error(
                "points and selected_data must have the same feature dimension");
        }
        if (selected_data.shape(0) == 0) {
            throw py::value_error("selected_data must contain at least one row");
        }
    }

    const Scalar* point_data = points.data();
    const Scalar* selected_ptr = has_warm_start ? selected_data.data() : nullptr;
    const py::ssize_t selected_count = has_warm_start ? selected_data.shape(0) : 0;
    const std::size_t n_points = static_cast<std::size_t>(point_count);
    const int threads = sampling_threads();
    const int step_threads = point_count >= kFpsParallelStepThreshold ? threads : 1;

    std::vector<Scalar> nearest_squared(
        n_points,
        std::numeric_limits<Scalar>::infinity());
    std::vector<unsigned char> selected_mask(n_points, 0);
    result.sampled_indices.reserve(static_cast<std::size_t>(requested_samples));
    result.coverage.reserve(static_cast<std::size_t>(requested_samples));
    result.radii.reserve(static_cast<std::size_t>(requested_samples));

    {
        py::gil_scoped_release release;
        std::vector<Scalar> mean(static_cast<std::size_t>(dimensions), Scalar{0});
        for (std::size_t point_idx = 0; point_idx < n_points; ++point_idx) {
            const Scalar* row_ptr = point_data + point_idx * static_cast<std::size_t>(dimensions);
            for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                mean[static_cast<std::size_t>(feature)] += row_ptr[feature];
            }
        }
        for (Scalar& value : mean) {
            value /= static_cast<Scalar>(point_count);
        }
        double total_variance = 0.0;
        for (std::size_t point_idx = 0; point_idx < n_points; ++point_idx) {
            const Scalar* row_ptr = point_data + point_idx * static_cast<std::size_t>(dimensions);
            for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                const double difference = static_cast<double>(row_ptr[feature])
                    - static_cast<double>(mean[static_cast<std::size_t>(feature)]);
                total_variance += difference * difference;
            }
        }

        struct TraceWorkerSummary {
            double residual = 0.0;
            Scalar radius_sq = Scalar{0};
            py::ssize_t farthest_idx = -1;
            Scalar farthest_sq = Scalar{-1};
        };

        struct TraceStepSummary {
            double coverage = 1.0;
            double radius = 0.0;
            py::ssize_t next_farthest = -1;
            Scalar next_farthest_sq = Scalar{-1};
        };

        auto reduce_trace = [&](const std::vector<TraceWorkerSummary>& partials) -> TraceStepSummary {
            double residual = 0.0;
            Scalar radius_sq = Scalar{0};
            py::ssize_t next_farthest = -1;
            Scalar next_farthest_sq = Scalar{-1};
            for (const auto& part : partials) {
                residual += part.residual;
                radius_sq = std::max(radius_sq, part.radius_sq);
                if (part.farthest_idx >= 0 && part.farthest_sq > next_farthest_sq) {
                    next_farthest_sq = part.farthest_sq;
                    next_farthest = part.farthest_idx;
                }
            }
            const double coverage = total_variance <= std::numeric_limits<double>::epsilon()
                ? 1.0
                : std::max(0.0, std::min(1.0, 1.0 - residual / total_variance));
            return {
                coverage,
                std::sqrt(static_cast<double>(radius_sq)),
                next_farthest,
                next_farthest_sq,
            };
        };

        const int step_workers = neptrainkit::native::resolve_worker_count(
            n_points, step_threads, 512
        );
        std::vector<TraceWorkerSummary> step_partials(static_cast<std::size_t>(step_workers));

        auto update_from_center = [&](py::ssize_t center_index) -> TraceStepSummary {
            const Scalar* center_ptr =
                point_data + static_cast<std::size_t>(center_index) * static_cast<std::size_t>(dimensions);
            TraceWorkerSummary empty_summary;
            std::fill(step_partials.begin(), step_partials.end(), empty_summary);
            neptrainkit::native::parallel_for_chunks(
                n_points,
                step_workers,
                [&](std::size_t begin, std::size_t end, int worker) {
                    TraceWorkerSummary local;
                    for (std::size_t point_idx = begin; point_idx < end; ++point_idx) {
                        if (selected_mask[point_idx]) continue;
                        const Scalar* row_ptr =
                            point_data + point_idx * static_cast<std::size_t>(dimensions);
                        Scalar distance_squared = Scalar{0};
                        for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                            const Scalar difference = row_ptr[feature] - center_ptr[feature];
                            distance_squared += difference * difference;
                        }
                        Scalar& nearest = nearest_squared[point_idx];
                        if (distance_squared < nearest) {
                            nearest = distance_squared;
                        }
                        const Scalar clamped = std::max(nearest, Scalar{0});
                        local.residual += static_cast<double>(clamped);
                        local.radius_sq = std::max(local.radius_sq, clamped);
                        if (nearest > local.farthest_sq) {
                            local.farthest_sq = nearest;
                            local.farthest_idx = static_cast<py::ssize_t>(point_idx);
                        }
                    }
                    step_partials[static_cast<std::size_t>(worker)] = local;
                },
                512
            );
            return reduce_trace(step_partials);
        };

        TraceStepSummary current_summary;
        if (has_warm_start) {
            const std::size_t work_per_point =
                static_cast<std::size_t>(selected_count) *
                static_cast<std::size_t>(std::max<py::ssize_t>(dimensions, 1));
            const std::size_t warm_min_chunk = std::max<std::size_t>(
                1, 32768 / std::max<std::size_t>(work_per_point, 1)
            );
            const int warm_workers = neptrainkit::native::resolve_worker_count(
                n_points, threads, warm_min_chunk
            );
            std::vector<TraceWorkerSummary> warm_partials(static_cast<std::size_t>(warm_workers));
            neptrainkit::native::parallel_for_chunks(
                n_points,
                warm_workers,
                [&](std::size_t begin, std::size_t end, int worker) {
                    TraceWorkerSummary local;
                    for (std::size_t point_idx = begin; point_idx < end; ++point_idx) {
                        const Scalar* row_ptr =
                            point_data + point_idx * static_cast<std::size_t>(dimensions);
                        Scalar best = std::numeric_limits<Scalar>::infinity();
                        for (py::ssize_t center = 0; center < selected_count; ++center) {
                            const Scalar* center_ptr =
                                selected_ptr + static_cast<std::size_t>(center) * static_cast<std::size_t>(dimensions);
                            Scalar distance_squared = Scalar{0};
                            for (py::ssize_t feature = 0; feature < dimensions; ++feature) {
                                const Scalar difference = row_ptr[feature] - center_ptr[feature];
                                distance_squared += difference * difference;
                            }
                            if (distance_squared < best) {
                                best = distance_squared;
                            }
                        }
                        nearest_squared[point_idx] = best;
                        const Scalar clamped = std::max(best, Scalar{0});
                        local.residual += static_cast<double>(clamped);
                        local.radius_sq = std::max(local.radius_sq, clamped);
                        if (best > local.farthest_sq) {
                            local.farthest_sq = best;
                            local.farthest_idx = static_cast<py::ssize_t>(point_idx);
                        }
                    }
                    warm_partials[static_cast<std::size_t>(worker)] = local;
                },
                warm_min_chunk
            );
            current_summary = reduce_trace(warm_partials);
            result.initial_coverage = current_summary.coverage;
            if (result.initial_coverage >= target_coverage) {
                return result;
            }
        } else {
            result.sampled_indices.push_back(0);
            selected_mask[0] = 1;
            nearest_squared[0] = Scalar{0};
            current_summary = update_from_center(0);
            result.coverage.push_back(current_summary.coverage);
            result.radii.push_back(current_summary.radius);
            if (current_summary.coverage >= target_coverage) {
                return result;
            }
        }

        while (static_cast<py::ssize_t>(result.sampled_indices.size())
               < requested_samples) {
            const py::ssize_t farthest = current_summary.next_farthest;
            const Scalar farthest_squared = current_summary.next_farthest_sq;
            if (farthest < 0 || !std::isfinite(farthest_squared)
                || farthest_squared <= Scalar{0}) {
                break;
            }

            result.sampled_indices.push_back(farthest);
            selected_mask[static_cast<std::size_t>(farthest)] = 1;
            nearest_squared[static_cast<std::size_t>(farthest)] = Scalar{0};
            current_summary = update_from_center(farthest);
            result.coverage.push_back(current_summary.coverage);
            result.radii.push_back(current_summary.radius);
            if (current_summary.coverage >= target_coverage) {
                break;
            }
        }
    }
    return result;
}

std::vector<py::ssize_t> farthest_point_sampling(
    const py::array& points,
    py::ssize_t requested_samples,
    double min_distance,
    const py::object& selected_data) {
    if (points.ndim() != 2) {
        throw py::value_error("points must be two dimensional");
    }
    const auto selected_array = selected_data.is_none()
        ? py::array()
        : py::array::ensure(selected_data);
    const bool use_float32 = points.dtype().is(py::dtype::of<float>())
        && (selected_data.is_none()
            || (selected_array
                && selected_array.dtype().is(py::dtype::of<float>())));
    if (use_float32) {
        auto typed_points = ContiguousArray<float>::ensure(points);
        if (!typed_points) {
            throw py::type_error("points must be a numeric array");
        }
        return farthest_point_sampling_impl<float>(
            typed_points,
            requested_samples,
            min_distance,
            selected_data);
    }
    auto typed_points = ContiguousArray<double>::ensure(points);
    if (!typed_points) {
        throw py::type_error("points must be a numeric array");
    }
    return farthest_point_sampling_impl<double>(
        typed_points,
        requested_samples,
        min_distance,
        selected_data);
}

py::tuple farthest_point_sampling_trace(
    const py::array& points,
    py::ssize_t requested_samples,
    double target_coverage,
    const py::object& selected_data) {
    if (points.ndim() != 2) {
        throw py::value_error("points must be two dimensional");
    }
    const auto selected_array = selected_data.is_none()
        ? py::array()
        : py::array::ensure(selected_data);
    const bool use_float32 = points.dtype().is(py::dtype::of<float>())
        && (selected_data.is_none()
            || (selected_array
                && selected_array.dtype().is(py::dtype::of<float>())));
    CoverageTraceResult result;
    if (use_float32) {
        auto typed_points = ContiguousArray<float>::ensure(points);
        if (!typed_points) {
            throw py::type_error("points must be a numeric array");
        }
        result = farthest_point_sampling_trace_impl<float>(
            typed_points,
            requested_samples,
            target_coverage,
            selected_data);
    } else {
        auto typed_points = ContiguousArray<double>::ensure(points);
        if (!typed_points) {
            throw py::type_error("points must be a numeric array");
        }
        result = farthest_point_sampling_trace_impl<double>(
            typed_points,
            requested_samples,
            target_coverage,
            selected_data);
    }
    return py::make_tuple(
        result.sampled_indices,
        result.coverage,
        result.radii,
        result.initial_coverage);
}

// Exact structure-view distances and conservative local-environment witnesses.
// Retiring an atom within the finest supported resolution preserves an upper
// bound on its distance. No pairwise distance matrix or group-local metric.
class CoverageState {
    ContiguousArray<double> points_, atoms_;
    ContiguousArray<long long> ends_, elements_, offsets_, species_;
    py::ssize_t count_, dimensions_, blocks_, atom_dimensions_, atom_count_;
    std::vector<double> nearest_, atomic_, local_scores_;
    std::vector<py::ssize_t> atom_order_, owners_, dirty_rows_;
    std::vector<unsigned char> chosen_;
    std::vector<unsigned char> dirty_;
    double atom_resolution_squared = 0.18 * 0.18;
    // A static index over candidate atoms with dynamic covering radii. Bounds
    // use leading orthogonal coordinates; leaf distances still use every axis.
    static constexpr int bound_dimensions = 8;
    struct AtomNode {
        std::array<double, bound_dimensions> low, high;
        py::ssize_t begin, end;
        int left = -1, right = -1;
        double radius = std::numeric_limits<double>::infinity();
    };
    std::vector<AtomNode> atom_nodes_;
    std::vector<std::pair<long long, int>> atom_roots_;

    int build_atom_node(py::ssize_t begin, py::ssize_t end) {
        AtomNode node;
        node.begin=begin; node.end=end;
        node.low.fill(std::numeric_limits<double>::infinity());
        node.high.fill(-std::numeric_limits<double>::infinity());
        const int dims=std::min<py::ssize_t>(bound_dimensions, atom_dimensions_);
        for (auto at=begin; at<end; ++at) {
            const double* point=atoms_.data()+atom_order_[at]*atom_dimensions_;
            for (int col=0; col<dims; ++col) {
                node.low[col]=std::min(node.low[col],point[col]);
                node.high[col]=std::max(node.high[col],point[col]);
            }
        }
        int index=static_cast<int>(atom_nodes_.size());
        atom_nodes_.push_back(node);
        if (end-begin>32 && dims) {
            int axis=0;
            for (int col=1; col<dims; ++col)
                if (node.high[col]-node.low[col]>node.high[axis]-node.low[axis]) axis=col;
            auto middle=begin+(end-begin)/2;
            std::nth_element(atom_order_.begin()+begin,atom_order_.begin()+middle,atom_order_.begin()+end,
                [&](py::ssize_t a,py::ssize_t b) {
                    return atoms_.data()[a*atom_dimensions_+axis]<atoms_.data()[b*atom_dimensions_+axis];
                });
            int left=build_atom_node(begin,middle), right=build_atom_node(middle,end);
            atom_nodes_[index].left=left; atom_nodes_[index].right=right;
        }
        return index;
    }

    void mark_dirty(py::ssize_t row) {
        if (!dirty_[row]) { dirty_[row]=1; dirty_rows_.push_back(row); }
    }

    bool node_intersects(const AtomNode& node, const std::vector<py::ssize_t>& centers) const {
        const double* atoms=atoms_.data();
        const int dims=std::min<py::ssize_t>(bound_dimensions,atom_dimensions_);
        for (auto center:centers) {
            double lower=0;
            for (int col=0; col<dims; ++col) {
                double value=atoms[center*atom_dimensions_+col];
                double delta=std::max(node.low[col]-value,std::max(value-node.high[col],0.0));
                lower+=delta*delta;
            }
            // Roundoff margin keeps this an exact pruning bound.
            if (lower<=node.radius*(1.0+1e-14)) return true;
        }
        return false;
    }

    // Same pruning as a depth-first update: leaves to refresh, and visited
    // internal nodes in post-order so radii can be rebuilt bottom-up.
    void collect_atom_nodes(int index, int group, std::vector<std::pair<int,int>>& leaves,
                            std::vector<int>& internal, const std::vector<py::ssize_t>& centers) const {
        const AtomNode& node=atom_nodes_[index];
        if (node.radius<=atom_resolution_squared || !node_intersects(node,centers)) return;
        if (node.left>=0) {
            collect_atom_nodes(node.left,group,leaves,internal,centers);
            collect_atom_nodes(node.right,group,leaves,internal,centers);
            internal.push_back(index);
            return;
        }
        leaves.emplace_back(index,group);
    }

    // Each atom belongs to exactly one leaf, so leaves update independently.
    void update_atom_leaf(int index, const std::vector<py::ssize_t>& centers,
                          std::vector<py::ssize_t>& changed) {
        AtomNode& node=atom_nodes_[index];
        const double* atoms=atoms_.data();
        const double retirement=atom_resolution_squared;
        double radius=0;
        for (auto at=node.begin; at<node.end; ++at) {
            auto row=atom_order_[at];
            if (chosen_[owners_[row]] || atomic_[row]<=retirement) continue;
            double best=atomic_[row];
            for (auto center:centers) {
                double squared=0;
                for (py::ssize_t col=0; col<atom_dimensions_ && squared<best; ++col) {
                    double delta=atoms[row*atom_dimensions_+col]-atoms[center*atom_dimensions_+col];
                    squared+=delta*delta;
                }
                if (squared<best) best=squared;
                if (best<=retirement) break;
            }
            if (best<atomic_[row]) { atomic_[row]=best; changed.push_back(owners_[row]); }
            if (best>retirement) radius=std::max(radius,best);
        }
        node.radius=radius;
    }
public:
    CoverageState(ContiguousArray<double> points, ContiguousArray<long long> ends,
                  ContiguousArray<long long> elements, ContiguousArray<double> atoms,
                  ContiguousArray<long long> offsets, ContiguousArray<long long> species,
                  py::ssize_t count)
        : points_(points), atoms_(atoms), ends_(ends), elements_(elements),
          offsets_(offsets), species_(species), count_(count) {
        if (points.ndim() != 2 || atoms.ndim() != 2 || ends.ndim() != 1 ||
            elements.ndim() != 1 || offsets.ndim() != 1 || species.ndim() != 1 ||
            count < 0 || count > points.shape(0) || elements.size() != points.shape(0) ||
            offsets.size() != points.shape(0) + 1 || species.size() != atoms.shape(0))
            throw py::value_error("coverage arrays are not aligned");
        dimensions_ = points.shape(1); blocks_ = ends.size(); atom_dimensions_ = atoms.shape(1);
        long long previous = 0;
        for (auto end : ends) {
            auto value = py::cast<long long>(end);
            if (value <= previous || value > dimensions_) throw py::value_error("invalid block offsets");
            previous = value;
        }
        if (!blocks_ || previous != dimensions_) throw py::value_error("invalid block dimensions");
        auto off = offsets.unchecked<1>();
        if (off(0) != 0 || off(off.shape(0)-1) != atoms.shape(0))
            throw py::value_error("invalid atom offsets");
        for (py::ssize_t i=1; i<off.shape(0); ++i)
            if (off(i) < off(i-1)) throw py::value_error("invalid atom offsets");
        for (py::ssize_t i=0; i<points.size(); ++i)
            if (!std::isfinite(points.data()[i])) throw py::value_error("features must be finite");
        for (py::ssize_t i=0; i<atoms.size(); ++i)
            if (!std::isfinite(atoms.data()[i])) throw py::value_error("features must be finite");
        atom_count_ = off(count);
        py::gil_scoped_release release;
        nearest_.assign(count*(blocks_+1), std::numeric_limits<double>::infinity());
        atomic_.assign(atom_count_, std::numeric_limits<double>::infinity());
        chosen_.assign(count, 0);
        dirty_.assign(count, 0);
        local_scores_.assign(count, atom_count_ ? std::numeric_limits<double>::infinity() : 0.0);
        owners_.resize(atom_count_);
        for (py::ssize_t row=0; row<count; ++row)
            for (py::ssize_t atom=off(row); atom<off(row+1); ++atom) {
                atom_order_.push_back(atom); owners_[atom]=row;
            }
        const auto* sp=species_.data();
        std::sort(atom_order_.begin(),atom_order_.end(),[&](py::ssize_t a,py::ssize_t b) {
            return sp[a]<sp[b];
        });
        for (py::ssize_t begin=0; begin<atom_count_;) {
            auto end=begin+1;
            while (end<atom_count_ && sp[atom_order_[end]]==sp[atom_order_[begin]]) ++end;
            auto species_id=sp[atom_order_[begin]];
            atom_roots_.emplace_back(species_id,build_atom_node(begin,end));
            begin=end;
        }
    }
    void refine_atoms(double resolution=0.0) {
        if (!std::isfinite(resolution) || resolution<0.0 || resolution*resolution>atom_resolution_squared)
            throw py::value_error("atomic resolution must be finite, nonnegative and no coarser");
        py::gil_scoped_release release;
        atom_resolution_squared = resolution*resolution;
        for (auto& node:atom_nodes_) node.radius=std::numeric_limits<double>::infinity();
        std::fill(local_scores_.begin(), local_scores_.end(), 0.0);
        for (py::ssize_t atom=0; atom<atom_count_; ++atom) {
            if (!chosen_[owners_[atom]] && atomic_[atom] > atom_resolution_squared) {
                local_scores_[owners_[atom]] = std::max(local_scores_[owners_[atom]], atomic_[atom]);
            }
        }
    }
    void add(py::ssize_t center) {
        if (center < 0 || center >= points_.shape(0)) throw py::value_error("invalid center");
        const double* points = points_.data();
        const auto* ends = ends_.data(); const auto* elements = elements_.data();
        const auto* offsets = offsets_.data(); const auto* species = species_.data();
        py::gil_scoped_release release;
        const int threads = sampling_threads();
        neptrainkit::native::parallel_for_chunks(
            static_cast<std::size_t>(count_),
            threads,
            [&](std::size_t first, std::size_t last) {
                for (std::size_t row_idx = first; row_idx < last; ++row_idx) {
                    const py::ssize_t row = static_cast<py::ssize_t>(row_idx);
                    if (chosen_[row] || elements[row] != elements[center]) continue;
                    double joint = 0.0;
                    py::ssize_t start = 0;
                    for (py::ssize_t block=0; block<blocks_; ++block) {
                        double squared = 0.0;
                        const double bound = std::max(nearest_[row*(blocks_+1)+block],
                                                      nearest_[row*(blocks_+1)+blocks_]);
                        for (py::ssize_t col=start; col<ends[block] && squared < bound; ++col) {
                            double delta = points[row*dimensions_+col] - points[center*dimensions_+col];
                            squared += delta*delta;
                        }
                        double& best = nearest_[row*(blocks_+1)+block];
                        if (squared<best) best=squared;
                        joint = std::max(joint, squared);
                        start = ends[block];
                    }
                    double& best = nearest_[row*(blocks_+1)+blocks_];
                    if (joint<best) best=joint;
                }
            },
            2048
        );
        if (center < count_) {
            chosen_[center] = 1;
            std::fill(nearest_.begin()+center*(blocks_+1), nearest_.begin()+(center+1)*(blocks_+1), 0.0);
            std::fill(atomic_.begin()+offsets[center], atomic_.begin()+offsets[center+1], 0.0);
            mark_dirty(center);
        }
        std::vector<std::vector<py::ssize_t>> centers;
        std::vector<std::pair<int,int>> leaves;
        std::vector<int> internal;
        for (const auto& root:atom_roots_) {
            std::vector<py::ssize_t> local;
            for (auto atom=offsets[center]; atom<offsets[center+1]; ++atom)
                if (species[atom]==root.first) local.push_back(atom);
            if (local.empty()) continue;
            centers.push_back(std::move(local));
            collect_atom_nodes(root.second,static_cast<int>(centers.size())-1,leaves,internal,centers.back());
        }
        const int leaf_workers = neptrainkit::native::resolve_worker_count(
            leaves.size(), threads, 8
        );
        std::vector<std::vector<py::ssize_t>> changed(static_cast<std::size_t>(leaf_workers));
        neptrainkit::native::parallel_for_chunks(
            leaves.size(),
            leaf_workers,
            [&](std::size_t first, std::size_t last, int worker) {
                for (std::size_t k = first; k < last; ++k)
                    update_atom_leaf(leaves[k].first, centers[leaves[k].second], changed[static_cast<std::size_t>(worker)]);
            },
            8
        );
        for (auto index:internal) {
            AtomNode& node=atom_nodes_[index];
            node.radius=std::max(atom_nodes_[node.left].radius,atom_nodes_[node.right].radius);
        }
        for (const auto& rows:changed)
            for (auto row:rows) mark_dirty(row);
        for (auto row:dirty_rows_) {
            double best=0;
            for (auto atom=offsets[row]; atom<offsets[row+1]; ++atom)
                if (atomic_[atom]>atom_resolution_squared) best=std::max(best,atomic_[atom]);
            local_scores_[row]=best; dirty_[row]=0;
        }
        dirty_rows_.clear();
    }
    py::array_t<double> scores() const {
        py::array_t<double> result(count_);
        auto output = result.mutable_unchecked<1>();
        py::gil_scoped_release release;
        for (py::ssize_t row=0; row<count_; ++row) {
            if (chosen_[row]) { output(row) = -1.0; continue; }
            double best = std::max(nearest_[row*(blocks_+1)+blocks_], local_scores_[row]);
            output(row) = std::sqrt(best);
        }
        return result;
    }
    py::array_t<double> distances() const {
        py::array_t<double> result({count_, blocks_+2});
        auto output = result.mutable_unchecked<2>();
        const auto* offsets = offsets_.data();
        py::gil_scoped_release release;
        for (py::ssize_t row=0; row<count_; ++row) {
            for (py::ssize_t col=0; col<=blocks_; ++col)
                output(row,col) = std::sqrt(nearest_[row*(blocks_+1)+col]);
            double best = 0.0;
            for (py::ssize_t atom=offsets[row]; atom<offsets[row+1]; ++atom) best=std::max(best,atomic_[atom]);
            output(row,blocks_+1)=std::sqrt(best);
        }
        return result;
    }
};

// Model-independent local inputs. No energies, forces, labels, or source names.
py::array_t<double> input_environment_features(
    ContiguousArray<double> positions, ContiguousArray<double> cell,
    ContiguousArray<bool> pbc, py::object spin_object) {
    if (positions.ndim()!=2 || positions.shape(1)!=3 || cell.ndim()!=2 ||
        cell.shape(0)!=3 || cell.shape(1)!=3 || pbc.ndim()!=1 || pbc.shape(0)!=3)
        throw py::value_error("invalid input geometry shapes");
    const auto n = positions.shape(0);
    const bool magnetic = !spin_object.is_none();
    ContiguousArray<double> spins;
    if (magnetic) {
        spins = ContiguousArray<double>::ensure(spin_object);
        if (!spins || spins.ndim()!=2 || spins.shape(0)!=n || spins.shape(1)!=3)
            throw py::value_error("invalid spin input shape");
    }
    for (auto array : {positions, cell})
        for (py::ssize_t i=0; i<array.size(); ++i)
            if (!std::isfinite(array.data()[i])) throw py::value_error("nonfinite geometry input");
    if (magnetic)
        for (py::ssize_t i=0; i<spins.size(); ++i)
            if (!std::isfinite(spins.data()[i])) throw py::value_error("nonfinite spin input");
    py::array_t<double> output({n, py::ssize_t(magnetic ? 17 : 12)});
    auto out = output.mutable_unchecked<2>();
    py::gil_scoped_release release;
    const neptrainkit::native::PeriodicNeighborSearch<double> search(
        positions.data(), n, cell.data(), pbc.data());
    const auto rows = search.query_knn(12, true);
    std::vector<double> magnitude(n, 0.0);
    if (magnetic)
        for (py::ssize_t i=0; i<n; ++i) {
            const double* s=spins.data()+3*i;
            magnitude[i]=std::sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
        }
    for (py::ssize_t i=0; i<n; ++i) {
        const auto& row = rows[i];
        for (int k=0; k<12; ++k)
            out(i,k) = row.empty() ? 0.0 : row[std::min<std::size_t>(k,row.size()-1)].distance;
        if (!magnetic) continue;
        out(i,12)=magnitude[i];
        double correlation=0.0, second=0.0, fourth=0.0, sixth=0.0;
        if (magnitude[i] > 1e-8) {
            const double* s=spins.data()+3*i;
            for (const auto& neighbor : row) {
                if (neighbor.distance <= 1e-12) continue;
                const double projection=(s[0]*neighbor.x+s[1]*neighbor.y+s[2]*neighbor.z)
                    / (magnitude[i]*neighbor.distance);
                const double square=projection*projection;
                second+=square; fourth+=square*square; sixth+=square*square*square;
                if (magnitude[neighbor.source]>1e-8) {
                    const double* other=spins.data()+3*neighbor.source;
                    correlation+=(s[0]*other[0]+s[1]*other[1]+s[2]*other[2])
                        /(magnitude[i]*magnitude[neighbor.source]);
                }
            }
        }
        const double count=std::max<std::size_t>(1,row.size());
        out(i,13)=correlation/count; out(i,14)=second/count;
        out(i,15)=fourth/count; out(i,16)=sixth/count;
    }
    return output;
}

}  // namespace

PYBIND11_MODULE(_sampling, module) {
    module.def("input_environment_features", &input_environment_features,
               py::arg("positions"), py::arg("cell"), py::arg("pbc"),
               py::arg("spins")=py::none());
    module.attr("coverage_api_version") = 8;
    py::class_<CoverageState>(module, "CoverageState")
        .def(py::init<ContiguousArray<double>, ContiguousArray<long long>,
                      ContiguousArray<long long>, ContiguousArray<double>,
                      ContiguousArray<long long>, ContiguousArray<long long>, py::ssize_t>())
        .def("add", &CoverageState::add)
        .def("refine_atoms", &CoverageState::refine_atoms, py::arg("resolution")=0.0)
        .def("scores", &CoverageState::scores)
        .def("distances", &CoverageState::distances);
    module.doc() = "Native numerical primitives for sampling workflows.";
    module.def(
        "farthest_point_sampling",
        &farthest_point_sampling,
        py::arg("points"),
        py::arg("n_samples"),
        py::arg("min_distance") = 0.1,
        py::arg("selected_data") = py::none(),
        "Run deterministic greedy FPS with a streaming distance field.");
    module.def(
        "farthest_point_sampling_trace",
        &farthest_point_sampling_trace,
        py::arg("points"),
        py::arg("n_samples"),
        py::arg("target_coverage") = 0.995,
        py::arg("selected_data") = py::none(),
        "Run FPS and return nested coverage and radius traces.");
}
