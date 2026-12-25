"""UI-independent defect and surface Make Dataset operations."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from math import comb, gcd
from typing import Any, Literal, Sequence

import numpy as np
from ase import Atom
from ase.build import surface
from ase.data import atomic_numbers
from ase.geometry import geometry
from scipy.stats.qmc import Sobol

from NepTrainKit.core.config_type import append_config_tag

from .errors import CardOperationError
from .geometry import wrapped_positions
from .labels import invalidate_changed_labels
from .operation import StructureOperation
from .sampling import derived_structure_seed


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return [value]


def _count_range(value: Any, *, label: str) -> tuple[int, int]:
    values = _as_list(value)
    if not values:
        raise CardOperationError('defect.count_range', '{label} must not be empty.', label=label)
    if len(values) == 1:
        low = high = int(values[0])
    elif len(values) == 2:
        low, high = [int(item) for item in values]
    else:
        raise CardOperationError('defect.count_range', '{label} must contain one or two values.', label=label)
    if low > high:
        raise CardOperationError('defect.count_range', '{label} minimum must be <= maximum.', label=label)
    return low, high


def _range_values(values: Sequence[float], *, include_step: bool = False) -> np.ndarray:
    if len(values) != 3:
        raise CardOperationError('defect.validation', 'Range must contain exactly three values: start, stop, step.')
    start, end, step = values
    start, end, step = float(start), float(end), float(step)
    if not np.all(np.isfinite([start, end, step])):
        raise CardOperationError('defect.range_values', 'Range values must be finite.')
    if step <= 0.0:
        raise CardOperationError('defect.range_values', 'Range step must be positive.')
    if end < start:
        start, end = end, start
    if include_step:
        return np.arange(start, end + step, step)
    return np.arange(start, end + step / 2, step)


def _parse_insert_species(tokens: str) -> tuple[list[str], list[float]]:
    """Parse and validate comma-separated ``Element[:weight]`` entries."""
    raw_tokens = [item.strip() for item in str(tokens or "").split(",")]
    entries = [item for item in raw_tokens if item]
    if not entries:
        raise ValueError(
            "InsertDefect: species must contain at least one element."
        )

    combined: dict[str, float] = {}
    for item in entries:
        if ":" in item:
            symbol, weight_text = item.split(":", 1)
            symbol = symbol.strip()
            try:
                weight = float(weight_text.strip())
            except (TypeError, ValueError) as exc:
                raise CardOperationError(
                    'defect.parse_insert_species',
                    'InsertDefect: invalid weight for element {value0}.',
                    value0=symbol or item,
                ) from exc
        else:
            symbol = item.strip()
            weight = 1.0

        if symbol not in atomic_numbers:
            raise ValueError(
                f"InsertDefect: unknown chemical element '{symbol}'."
            )
        if not np.isfinite(weight) or weight <= 0.0:
            raise CardOperationError(
                'defect.parse_insert_species',
                'InsertDefect: weight for {symbol} must be finite and positive.',
                symbol=symbol,
            )
        combined[symbol] = combined.get(symbol, 0.0) + weight

    species = list(combined)
    raw_weights = np.asarray([combined[symbol] for symbol in species], dtype=float)
    weights = (raw_weights / raw_weights.sum()).tolist()
    return species, weights


@dataclass(frozen=True)
class RandomVacancyParams:
    """Parameters for rule-based random vacancy generation."""

    rules: list[dict[str, Any]] = field(default_factory=list)
    max_structures: int = 1
    use_seed: bool = False
    seed: int = 0


class RandomVacancyOperation(StructureOperation):
    """Create unique vacancy structures by removing atoms matched by explicit rules."""

    _MAX_ATTEMPTS_PER_OUTPUT = 20

    @classmethod
    def _validated_rules(cls, structure, rules: Any) -> list[dict[str, Any]]:
        if not isinstance(rules, list) or not rules:
            raise CardOperationError(
                "targeted_vacancy_missing_rules",
                "Targeted Vacancy requires at least one vacancy rule.",
            )
        if len(structure) <= 1:
            raise CardOperationError(
                "targeted_vacancy_too_few_atoms",
                "Targeted Vacancy requires at least two atoms.",
            )

        symbols = np.asarray(structure.get_chemical_symbols(), dtype=object)
        normalized: list[dict[str, Any]] = []
        for rule_index, rule in enumerate(rules, start=1):
            if not isinstance(rule, dict):
                raise CardOperationError(
                    "targeted_vacancy_invalid_rule",
                    "Vacancy rule {rule} is invalid.",
                    rule=rule_index,
                )

            element = str(rule.get("element", "") or "").strip()
            if not element:
                raise CardOperationError(
                    "targeted_vacancy_missing_element",
                    "Vacancy rule {rule} requires an element.",
                    rule=rule_index,
                )

            try:
                count_min, count_max = _count_range(
                    rule.get("count", []),
                    label=f"Vacancy rule {rule_index} count",
                )
            except (TypeError, ValueError) as exc:
                raise CardOperationError(
                    "targeted_vacancy_invalid_count_range",
                    "Vacancy rule {rule} needs one integer count or an ordered minimum/maximum pair.",
                    rule=rule_index,
                ) from exc
            if count_min < 0:
                raise CardOperationError(
                    "targeted_vacancy_negative_count",
                    "Vacancy rule {rule} count must be at least 0.",
                    rule=rule_index,
                )

            count_mode = str(rule.get("count_mode", "") or "").strip().lower()
            if not count_mode:
                count_mode = "fixed" if count_min == count_max else "random"
            if count_mode not in {"fixed", "random"}:
                raise CardOperationError(
                    "targeted_vacancy_invalid_count_mode",
                    "Vacancy rule {rule} count mode must be Fixed count or Random range.",
                    rule=rule_index,
                )
            if count_mode == "fixed":
                if count_min != count_max:
                    raise CardOperationError(
                        "targeted_vacancy_fixed_count_mismatch",
                        "Vacancy rule {rule} fixed count must use the same minimum and maximum.",
                        rule=rule_index,
                    )
                if count_min == 0:
                    raise CardOperationError(
                        "targeted_vacancy_zero_fixed_count",
                        "Vacancy rule {rule} fixed count must be at least 1.",
                        rule=rule_index,
                    )
            elif count_max == 0:
                raise CardOperationError(
                    "targeted_vacancy_empty_random_range",
                    "Vacancy rule {rule} random range must allow at least one vacancy.",
                    rule=rule_index,
                )

            raw_groups = rule.get("group")
            groups = [str(value).strip() for value in _as_list(raw_groups) if str(value).strip()]
            candidate_mask = symbols == element
            group_constraint_requested = raw_groups is not None and not (
                isinstance(raw_groups, str) and not raw_groups.strip()
            )
            if isinstance(raw_groups, (list, tuple, np.ndarray)) and len(raw_groups) == 0:
                group_constraint_requested = False
            if group_constraint_requested:
                if not groups:
                    raise CardOperationError(
                        "targeted_vacancy_empty_group",
                        "Vacancy rule {rule} group must contain at least one non-empty label.",
                        rule=rule_index,
                    )
                if "group" not in structure.arrays:
                    raise CardOperationError(
                        "targeted_vacancy_missing_group_array",
                        "Vacancy rule {rule} requests group labels, but the input structure has no group array.",
                        rule=rule_index,
                    )
                group_values = np.asarray(structure.arrays["group"], dtype=object)
                candidate_mask &= np.isin(group_values, groups)

            candidate_count = int(np.count_nonzero(candidate_mask))
            target = element if not groups else f"{element} in group {','.join(groups)}"
            if candidate_count == 0:
                raise CardOperationError(
                    "targeted_vacancy_no_matches",
                    "Vacancy rule {rule} matched no atoms ({target}).",
                    rule=rule_index,
                    target=target,
                )
            if count_max > candidate_count:
                raise CardOperationError(
                    "targeted_vacancy_count_exceeds_matches",
                    "Vacancy rule {rule} requests up to {requested} vacancies, but only {available} atoms match ({target}).",
                    rule=rule_index,
                    requested=count_max,
                    available=candidate_count,
                    target=target,
                )

            normalized.append(
                {
                    "element": element,
                    "groups": groups,
                    "count_mode": count_mode,
                    "count_min": count_min,
                    "count_max": count_max,
                    "candidate_mask": candidate_mask,
                    "candidate_count": candidate_count,
                }
            )
        return normalized

    @classmethod
    def rule_match_summary(cls, structure, rules: Any) -> list[dict[str, Any]]:
        """Validate rules and return candidate counts for UI previews."""
        return [
            {
                "element": rule["element"],
                "groups": list(rule["groups"]),
                "count_mode": rule["count_mode"],
                "count_min": rule["count_min"],
                "count_max": rule["count_max"],
                "candidate_count": rule["candidate_count"],
            }
            for rule in cls._validated_rules(structure, rules)
        ]

    @staticmethod
    def _output_upper_bound(rules: list[dict[str, Any]], requested: int) -> int:
        possible_outputs = 1
        for rule in rules:
            possible_for_rule = 0
            for count in range(rule["count_min"], rule["count_max"] + 1):
                possible_for_rule += comb(rule["candidate_count"], count)
                if possible_for_rule >= requested:
                    possible_for_rule = requested
                    break
            possible_outputs = min(requested, possible_outputs * possible_for_rule)
            if possible_outputs >= requested:
                return requested
        return possible_outputs

    @classmethod
    def maximum_unique_outputs(cls, structure, rules: Any, requested: int) -> int:
        """Return a safe upper bound for distinct deletion patterns."""
        requested = int(requested)
        if requested <= 0:
            raise CardOperationError(
                "targeted_vacancy_invalid_output_limit",
                "Maximum outputs per input must be at least 1.",
            )
        return cls._output_upper_bound(cls._validated_rules(structure, rules), requested)

    @classmethod
    def preview_summary(cls, structure, rules: Any, requested: int) -> dict[str, Any]:
        """Return rule counts, an output upper bound, and candidate-pool overlap."""
        requested = int(requested)
        if requested <= 0:
            raise CardOperationError(
                "targeted_vacancy_invalid_output_limit",
                "Maximum outputs per input must be at least 1.",
            )
        normalized = cls._validated_rules(structure, rules)
        overlap = any(
            bool(np.any(left["candidate_mask"] & right["candidate_mask"]))
            for index, left in enumerate(normalized)
            for right in normalized[index + 1 :]
        )
        rule_summaries = [
            {
                "element": rule["element"],
                "groups": list(rule["groups"]),
                "count_mode": rule["count_mode"],
                "count_min": rule["count_min"],
                "count_max": rule["count_max"],
                "candidate_count": rule["candidate_count"],
            }
            for rule in normalized
        ]
        return {
            "rules": rule_summaries,
            "maximum_outputs": cls._output_upper_bound(normalized, requested),
            "overlapping_candidates": overlap,
        }

    @invalidate_changed_labels
    def run_structure(self, structure, params: RandomVacancyParams) -> list:
        max_structures = int(params.max_structures)
        if max_structures <= 0:
            raise CardOperationError(
                "targeted_vacancy_invalid_output_limit",
                "Maximum outputs per input must be at least 1.",
            )
        seed = int(params.seed)
        if params.use_seed and seed < 0:
            raise CardOperationError(
                "targeted_vacancy_invalid_seed",
                "Random seed must be at least 0.",
            )

        rules = self._validated_rules(structure, params.rules)
        if params.use_seed:
            rng = np.random.default_rng(
                derived_structure_seed(seed, structure)
            )
        else:
            rng = np.random.default_rng()

        structure_list = []
        seen_deletions: set[tuple[int, ...]] = set()
        target_outputs = self._output_upper_bound(rules, max_structures)
        max_attempts = max(100, target_outputs * self._MAX_ATTEMPTS_PER_OUTPUT)
        for _ in range(max_attempts):
            new_structure = structure.copy()
            keep_mask = np.ones(len(new_structure), dtype=bool)
            total_remove = 0
            attempt_is_valid = True
            for rule in rules:
                if rule["count_mode"] == "fixed":
                    remove_num = rule["count_min"]
                else:
                    remove_num = int(rng.integers(rule["count_min"], rule["count_max"] + 1))
                if remove_num <= 0:
                    continue

                candidate_indices = np.nonzero(keep_mask & rule["candidate_mask"])[0]
                if remove_num > len(candidate_indices):
                    attempt_is_valid = False
                    break

                idxs = rng.choice(candidate_indices, remove_num, replace=False)
                keep_mask[np.asarray(idxs, dtype=int)] = False
                total_remove += remove_num

            if not attempt_is_valid:
                continue
            if total_remove >= len(structure):
                continue

            deletion_key = tuple(int(index) for index in np.nonzero(~keep_mask)[0])
            if deletion_key in seen_deletions:
                continue
            seen_deletions.add(deletion_key)

            if total_remove:
                del new_structure[~keep_mask]
                append_config_tag(new_structure, f"Vac(n={total_remove})")
            structure_list.append(new_structure)
            if len(structure_list) >= target_outputs:
                break
        if not structure_list:
            raise CardOperationError(
                "targeted_vacancy_no_valid_output",
                "Targeted Vacancy could not generate a valid non-empty structure. "
                "Reduce overlapping rule counts, broaden the groups, or expand the structure.",
            )
        return structure_list


@dataclass(frozen=True)
class VacancyDefectParams:
    """Parameters for stochastic vacancy-defect sampling."""

    engine_type: Literal[0, 1] = 1
    num_condition: int = 1
    use_num: bool = True
    concentration_condition: float = 0.01
    count_mode: Literal["fixed", "random"] = "fixed"
    max_structures: int = 1
    use_seed: bool = False
    seed: int = 0


class VacancyDefectOperation(StructureOperation):
    """Sample unique global vacancy patterns by count or concentration."""

    _MAX_SOBOL_ATOMS = Sobol.MAXDIM - 1
    _MAX_ATTEMPTS_PER_OUTPUT = 20
    _SOBOL_BATCH_BYTES = 8 * 1024 * 1024

    @classmethod
    def _validated_settings(cls, structure, params: VacancyDefectParams) -> dict[str, Any]:
        n_atoms = len(structure)
        if n_atoms <= 1:
            raise CardOperationError(
                "global_vacancy_too_few_atoms",
                "Global Vacancy requires at least two atoms.",
            )

        try:
            engine_type = int(params.engine_type)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(
                "global_vacancy_invalid_engine",
                "Site sampling must be Uniform or Sobol.",
            ) from exc
        if engine_type not in {0, 1}:
            raise CardOperationError(
                "global_vacancy_invalid_engine",
                "Site sampling must be Uniform or Sobol.",
            )

        count_mode = str(params.count_mode).strip().lower()
        if count_mode not in {"fixed", "random"}:
            raise CardOperationError(
                "global_vacancy_invalid_count_mode",
                "Vacancies per output must be Fixed or Variable.",
            )

        try:
            max_structures_value = float(params.max_structures)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(
                "global_vacancy_invalid_output_limit",
                "Maximum outputs per input must be a positive integer.",
            ) from exc
        if not np.isfinite(max_structures_value) or not max_structures_value.is_integer():
            raise CardOperationError(
                "global_vacancy_invalid_output_limit",
                "Maximum outputs per input must be a positive integer.",
            )
        max_structures = int(max_structures_value)
        if max_structures <= 0:
            raise CardOperationError(
                "global_vacancy_invalid_output_limit",
                "Maximum outputs per input must be a positive integer.",
            )

        if params.use_num:
            try:
                count_value = float(params.num_condition)
            except (TypeError, ValueError) as exc:
                raise CardOperationError(
                    "global_vacancy_noninteger_count",
                    "Vacancies must be an integer.",
                ) from exc
            if not np.isfinite(count_value) or not count_value.is_integer():
                raise CardOperationError(
                    "global_vacancy_noninteger_count",
                    "Vacancies must be an integer.",
                )
            max_defects = int(count_value)
            if max_defects <= 0:
                raise CardOperationError(
                    "global_vacancy_invalid_count",
                    "Vacancies must be at least 1.",
                )
            if max_defects >= n_atoms:
                raise CardOperationError(
                    "global_vacancy_count_exceeds_atoms",
                    "Vacancies must be at most {maximum} for this input so at least one atom remains.",
                    maximum=n_atoms - 1,
                )
        else:
            try:
                fraction = float(params.concentration_condition)
            except (TypeError, ValueError) as exc:
                raise CardOperationError(
                    "global_vacancy_invalid_fraction",
                    "Vacancy fraction must be greater than 0 and less than 1.",
                ) from exc
            if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
                raise CardOperationError(
                    "global_vacancy_invalid_fraction",
                    "Vacancy fraction must be greater than 0 and less than 1.",
                )
            max_defects = int(fraction * n_atoms)
            if max_defects <= 0:
                minimum = 1.0 / n_atoms
                raise CardOperationError(
                    "global_vacancy_fraction_too_small",
                    "Vacancy fraction is too small for this input; use at least {minimum} to remove one atom.",
                    minimum=f"{minimum:.6g}",
                )

        if engine_type == 0 and n_atoms > cls._MAX_SOBOL_ATOMS:
            raise CardOperationError(
                "global_vacancy_sobol_too_large",
                "Sobol sampling supports at most {maximum} atoms; use Uniform for larger inputs.",
                maximum=cls._MAX_SOBOL_ATOMS,
            )

        try:
            seed = int(params.seed)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(
                "global_vacancy_invalid_seed",
                "Random seed must be an integer.",
            ) from exc
        if params.use_seed and seed < 0:
            raise CardOperationError(
                "global_vacancy_negative_seed",
                "Random seed must be at least 0.",
            )
        derived_seed = None
        if params.use_seed:
            derived_seed = derived_structure_seed(seed, structure)

        min_defects = max_defects if count_mode == "fixed" else 1
        possible_outputs = 0
        for count in range(min_defects, max_defects + 1):
            possible_outputs += comb(n_atoms, count)
            if possible_outputs >= max_structures:
                possible_outputs = max_structures
                break

        return {
            "n_atoms": n_atoms,
            "engine_type": engine_type,
            "count_mode": count_mode,
            "min_defects": min_defects,
            "max_defects": max_defects,
            "max_structures": max_structures,
            "target_outputs": possible_outputs,
            "derived_seed": derived_seed,
        }

    @classmethod
    def sampling_summary(cls, structure, params: VacancyDefectParams) -> dict[str, Any]:
        """Validate settings and return resolved counts for UI previews."""
        settings = cls._validated_settings(structure, params)
        return {
            key: settings[key]
            for key in (
                "n_atoms",
                "engine_type",
                "count_mode",
                "min_defects",
                "max_defects",
                "target_outputs",
            )
        }

    @staticmethod
    def _append_unique(
        structure,
        defect_indices,
        seen_deletions: set[tuple[int, ...]],
        structure_list: list,
    ) -> bool:
        deletion_key = tuple(int(index) for index in np.sort(defect_indices))
        if deletion_key in seen_deletions:
            return False
        seen_deletions.add(deletion_key)

        new_structure = structure.copy()
        mask = np.zeros(len(structure), dtype=bool)
        mask[np.asarray(deletion_key, dtype=int)] = True
        del new_structure[mask]
        append_config_tag(new_structure, f"Vac(n={len(deletion_key)})")
        structure_list.append(new_structure)
        return True

    @invalidate_changed_labels
    def run_structure(self, structure, params: VacancyDefectParams) -> list:
        settings = self._validated_settings(structure, params)
        n_atoms = settings["n_atoms"]
        target_outputs = settings["target_outputs"]
        max_defects = settings["max_defects"]
        fixed_count = settings["count_mode"] == "fixed"
        base_seed = settings["derived_seed"]

        structure_list = []
        seen_deletions: set[tuple[int, ...]] = set()
        if settings["engine_type"] == 0:
            sobol_engine = Sobol(d=n_atoms + 1, scramble=True, seed=base_seed)
            sobol_draws = 1 << (max(1, target_outputs * 2) - 1).bit_length()
            row_bytes = 8 * (n_atoms + 1)
            batch_size = max(
                1,
                min(256, self._SOBOL_BATCH_BYTES // max(1, row_bytes)),
            )
            generated = 0
            while generated < sobol_draws and len(structure_list) < target_outputs:
                current_batch = min(batch_size, sobol_draws - generated)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="The balance properties of Sobol",
                        category=UserWarning,
                    )
                    sobol_seq = sobol_engine.random(current_batch)
                generated += current_batch
                for point in sobol_seq:
                    if fixed_count:
                        target_defects = max_defects
                    else:
                        target_defects = 1 + int(point[0] * max_defects)
                        target_defects = min(target_defects, max_defects)
                    position_scores = point[1:]
                    defect_indices = np.argpartition(
                        position_scores,
                        target_defects - 1,
                    )[:target_defects]
                    self._append_unique(
                        structure,
                        defect_indices,
                        seen_deletions,
                        structure_list,
                    )
                    if len(structure_list) >= target_outputs:
                        break
        else:
            rng = np.random.default_rng(base_seed)
            max_attempts = max(
                100,
                target_outputs * self._MAX_ATTEMPTS_PER_OUTPUT,
            )
            for _ in range(max_attempts):
                if fixed_count:
                    target_defects = max_defects
                else:
                    target_defects = int(rng.integers(1, max_defects + 1))
                defect_indices = rng.choice(
                    n_atoms,
                    target_defects,
                    replace=False,
                )
                self._append_unique(
                    structure,
                    defect_indices,
                    seen_deletions,
                    structure_list,
                )
                if len(structure_list) >= target_outputs:
                    break
        return structure_list


@dataclass(frozen=True)
class StackingFaultParams:
    """Parameters for stacking-fault displacement generation."""

    hkl: Sequence[int] = (1, 1, 1)
    step: Sequence[float] = (0.0, 1.0, 0.5)
    layers: int = 1


class StackingFaultOperation(StructureOperation):
    """Generate displaced structures across a stacking-fault plane."""

    @invalidate_changed_labels
    def run_structure(self, structure, params: StackingFaultParams) -> list:
        if len(params.hkl) != 3:
            raise CardOperationError(
                "stacking_fault.invalid_hkl_length",
                "Stacking Fault hkl must contain exactly three integers.",
            )
        if len(params.step) != 3:
            raise CardOperationError(
                'defect.validation',
                'StackingFault step must contain exactly three values: start, stop, step.',
            )
        h, k, l = [int(value) for value in params.hkl]
        step_start, step_end, step_step = [float(value) for value in params.step]
        num_layers = int(params.layers)
        if num_layers <= 0:
            raise CardOperationError('defect.validation', 'StackingFault layers must be >= 1.')

        cell = structure.cell.array
        if len(structure) == 0:
            raise CardOperationError('defect.validation', 'StackingFault requires at least one atom.')
        recip = np.linalg.inv(cell).T
        normal = h * recip[0] + k * recip[1] + l * recip[2]
        if np.linalg.norm(normal) < 1e-8:
            return [structure.copy()]
        normal = normal / np.linalg.norm(normal)

        positions = structure.get_positions()
        basis = np.eye(3)
        non_parallel_vector = basis[int(np.argmin(np.abs(basis @ normal)))]
        slip_direction = np.cross(normal, non_parallel_vector)
        slip_direction = slip_direction / np.linalg.norm(slip_direction)

        coord = positions @ normal
        unique_coords = np.unique(np.round(coord, 8))
        unique_coords.sort()
        if num_layers >= len(unique_coords):
            plane_pos = unique_coords[len(unique_coords) // 2]
        else:
            plane_pos = unique_coords[num_layers - 1]
        mask = coord >= plane_pos

        structure_list = []
        for displacement in _range_values((step_start, step_end, step_step)):
            new_structure = structure.copy()
            pos = new_structure.positions.copy()
            pos[mask] += slip_direction * displacement
            new_structure.set_positions(wrapped_positions(new_structure, pos))
            append_config_tag(new_structure, f"SF(hkl={h}{k}{l},d={displacement:g})")
            structure_list.append(new_structure)
        return structure_list


@dataclass(frozen=True)
class StrictGSFEPathParams:
    """Parameters for unrelaxed GSFE path generation with explicit slip geometry."""

    plane_hkl: Sequence[int] = (0, 0, 1)
    slip_uvw: Sequence[int] = (1, 0, 0)
    displacement_range: Sequence[float] = (0.0, 1.0, 0.1)
    displacement_unit: Literal["fraction_of_vector", "angstrom"] = "fraction_of_vector"
    cut_mode: Literal["middle", "fractional", "layer_index"] = "middle"
    cut_fraction: float = 0.5
    layer_index: int = 0
    wrap: bool = True


class StrictGSFEPathOperation(StructureOperation):
    """Generate unrelaxed generalized stacking-fault structures."""

    @classmethod
    def geometry_summary(
        cls,
        structure,
        params: StrictGSFEPathParams,
    ) -> dict[str, Any]:
        """Validate the geometry and return resolved values for UI previews."""
        settings = cls._validated_settings(structure, params)
        return {
            "atom_count": len(structure),
            "layer_count": settings["layer_count"],
            "stationary_count": int(np.count_nonzero(~settings["mask"])),
            "moved_count": int(np.count_nonzero(settings["mask"])),
            "slip_length": settings["slip_norm"],
            "output_count": len(settings["values"]),
            "cut_position": settings["cut_position"],
            "values": tuple(float(value) for value in settings["values"]),
        }

    @classmethod
    def _validated_settings(
        cls,
        structure,
        params: StrictGSFEPathParams,
    ) -> dict[str, Any]:
        if len(structure) == 0:
            raise CardOperationError(
                "gsfe_empty_input",
                "GSFE Path requires at least one atom.",
            )
        cell = np.asarray(structure.cell.array, dtype=float)
        if (
            cell.shape != (3, 3)
            or not np.all(np.isfinite(cell))
            or abs(float(np.linalg.det(cell))) <= 1e-12
        ):
            raise CardOperationError(
                "gsfe_invalid_cell",
                "GSFE Path requires a finite, nonsingular 3×3 cell.",
            )

        hkl = cls._int_triplet(params.plane_hkl, "Fault-plane indices")
        uvw = cls._int_triplet(params.slip_uvw, "Shift-direction indices")
        if not np.any(hkl):
            raise CardOperationError(
                "gsfe_zero_plane",
                "The fault-plane indices must not all be zero.",
            )
        if not np.any(uvw):
            raise CardOperationError(
                "gsfe_zero_direction",
                "The in-plane direction must not be zero.",
            )

        normal = cls.plane_normal(cell, hkl)
        cls._validate_slab_oriented(cell, normal)
        slip = np.asarray(uvw, dtype=float) @ cell
        slip_norm = float(np.linalg.norm(slip))
        if slip_norm <= 1e-12:
            raise CardOperationError(
                "gsfe_zero_slip_vector",
                "The in-plane indices produce a zero shift vector.",
            )
        normal_component = float(np.dot(slip, normal))
        if abs(normal_component) > 1e-8 * slip_norm:
            raise CardOperationError(
                "gsfe_direction_out_of_plane",
                "The shift direction must lie in the fault plane.",
            )

        unit = str(params.displacement_unit)
        if unit == "fraction_of_vector":
            displacement_vector = slip
        elif unit == "angstrom":
            displacement_vector = slip / slip_norm
        else:
            raise CardOperationError(
                "gsfe_invalid_unit",
                "Displacement unit must be Vector fraction or Å distance.",
            )

        positions = np.asarray(structure.get_positions(), dtype=float)
        if positions.shape != (len(structure), 3) or not np.all(np.isfinite(positions)):
            raise CardOperationError(
                "gsfe_invalid_positions",
                "GSFE Path requires finite Cartesian atom positions.",
            )
        coord = positions @ normal
        mask, cut_position, layer_count = cls._resolved_cut(coord, params)
        try:
            values = _range_values(params.displacement_range)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(
                "gsfe_invalid_displacement_path",
                "Displacement path needs a start, end, and positive step.",
            ) from exc
        return {
            "cell": cell,
            "hkl": hkl,
            "uvw": uvw,
            "normal": normal,
            "slip": slip,
            "slip_norm": slip_norm,
            "displacement_vector": displacement_vector,
            "positions": positions,
            "mask": mask,
            "values": values,
            "cut_position": cut_position,
            "layer_count": layer_count,
        }

    @invalidate_changed_labels
    def run_structure(self, structure, params: StrictGSFEPathParams) -> list:
        settings = self._validated_settings(structure, params)
        hkl = settings["hkl"]
        uvw = settings["uvw"]
        positions = settings["positions"]
        mask = settings["mask"]
        displacement_vector = settings["displacement_vector"]

        out = []
        for value in settings["values"]:
            atoms = structure.copy()
            if abs(float(value)) > 1e-15:
                new_positions = positions.copy()
                new_positions[mask] += float(value) * displacement_vector
                if params.wrap:
                    new_positions = wrapped_positions(atoms, new_positions)
                atoms.set_positions(new_positions)
            tag = f"GSFE(hkl={self._tag_triplet(hkl)},uvw={self._tag_triplet(uvw)},d={float(value):g})"
            append_config_tag(atoms, tag)
            out.append(atoms)
        return out

    @staticmethod
    def _int_triplet(values: Sequence[int], label: str) -> tuple[int, int, int]:
        if len(values) != 3:
            raise CardOperationError(
                "gsfe_invalid_index_triplet",
                "{label} must contain exactly three integers.",
                label=label,
            )
        resolved = []
        for value in values:
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise CardOperationError(
                    "gsfe_invalid_index_triplet",
                    "{label} must contain exactly three integers.",
                    label=label,
                ) from exc
            if not np.isfinite(numeric) or not numeric.is_integer():
                raise CardOperationError(
                    "gsfe_invalid_index_triplet",
                    "{label} must contain exactly three integers.",
                    label=label,
                )
            resolved.append(int(numeric))
        return tuple(resolved)  # pyright: ignore[reportReturnType]

    @staticmethod
    def _tag_triplet(values: Sequence[int]) -> str:
        return "".join(str(int(value)) for value in values)

    @staticmethod
    def plane_normal(cell: np.ndarray, hkl: Sequence[int]) -> np.ndarray:
        recip = np.linalg.inv(np.asarray(cell, dtype=float)).T
        normal = np.asarray(hkl, dtype=float) @ recip
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            raise CardOperationError(
                "gsfe_zero_plane_normal",
                "The fault-plane indices produce a zero normal.",
            )
        return normal / norm

    @staticmethod
    def _validate_slab_oriented(cell: np.ndarray, normal: np.ndarray) -> None:
        c_axis = np.asarray(cell, dtype=float)[2]
        c_norm = float(np.linalg.norm(c_axis))
        if c_norm <= 1e-12:
            raise CardOperationError(
                "gsfe_zero_third_vector",
                "GSFE Path requires a nonzero third cell vector.",
            )
        parallel_error = float(np.linalg.norm(np.cross(c_axis / c_norm, normal)))
        if parallel_error > 1e-6:
            raise CardOperationError(
                "gsfe_cell_not_oriented",
                "The third cell vector must be normal to the current ab fault plane.",
            )

    @staticmethod
    def _resolved_cut(
        coord: np.ndarray,
        params: StrictGSFEPathParams,
    ) -> tuple[np.ndarray, float, int]:
        coord = np.asarray(coord, dtype=float)
        if coord.ndim != 1 or len(coord) == 0 or not np.all(np.isfinite(coord)):
            raise CardOperationError(
                "gsfe_invalid_projected_coordinates",
                "GSFE Path requires finite projected atom coordinates.",
            )
        layers = np.unique(np.round(coord, 8))
        layers.sort()
        if len(layers) < 2:
            raise CardOperationError(
                "gsfe_too_few_layers",
                "GSFE Path requires atoms on at least two distinct layers.",
            )

        mode = str(params.cut_mode).strip().lower()
        if mode == "middle":
            lower_index = (len(layers) - 1) // 2
            cut = float(0.5 * (layers[lower_index] + layers[lower_index + 1]))
        elif mode == "fractional":
            fraction = float(params.cut_fraction)
            if not np.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
                raise CardOperationError(
                    "gsfe_invalid_cut_fraction",
                    "Thickness fraction must be between 0 and 1.",
                )
            cut = float(coord.min() + fraction * (coord.max() - coord.min()))
        elif mode == "layer_index":
            index = StrictGSFEPathOperation._strict_integer(
                params.layer_index,
                "Lower layer index",
            )
            if index < 0 or index >= len(layers) - 1:
                raise CardOperationError(
                    "gsfe_invalid_layer_index",
                    "Lower layer index must select a layer below the top layer.",
                )
            cut = float(0.5 * (layers[index] + layers[index + 1]))
        else:
            raise CardOperationError(
                "gsfe_invalid_cut_mode",
                "Cut position must be Middle, Thickness, or Layer index.",
            )
        mask = coord > cut + 1e-10
        moved = int(np.count_nonzero(mask))
        if moved == 0 or moved == len(coord):
            raise CardOperationError(
                "gsfe_empty_cut_side",
                "The cut must leave atoms on both sides; adjust its position.",
            )
        return mask, cut, len(layers)

    @staticmethod
    def _strict_integer(value: Any, label: str) -> int:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(
                "gsfe_noninteger_value",
                "{label} must be an integer.",
                label=label,
            ) from exc
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise CardOperationError(
                "gsfe_noninteger_value",
                "{label} must be an integer.",
                label=label,
            )
        return int(numeric)

    @classmethod
    def cut_mask(cls, coord: np.ndarray, params: StrictGSFEPathParams) -> np.ndarray:
        """Return the atoms above the resolved interlayer cut."""
        mask, _, _ = cls._resolved_cut(coord, params)
        return mask


@dataclass(frozen=True)
class RandomSlabParams:
    """Parameters for a deterministic surface-slab scan."""

    hkl_list: Sequence[Sequence[int]] = ((1, 0, 0), (1, 1, 0), (1, 1, 1))
    layer_range: Sequence[int] = (3, 6, 1)
    vacuum_range: Sequence[float] = (10.0, 10.0, 1.0)
    normal_pbc: bool = True
    max_outputs: int = 200
    max_generated_atoms: int = 200_000


@dataclass(frozen=True)
class RandomSlabPlan:
    """Validated exact output sizes for one bulk input."""

    hkl_list: tuple[tuple[int, int, int], ...]
    repeats: tuple[int, ...]
    vacuums: tuple[float, ...]
    outputs: int
    min_atoms_per_output: int
    max_atoms_per_output: int
    generated_atoms: int
    max_outputs: int
    max_generated_atoms: int


class RandomSlabOperation(StructureOperation):
    """Construct slabs across explicit Miller planes and geometry ranges."""

    @invalidate_changed_labels
    def run_structure(self, structure, params: RandomSlabParams) -> list:
        plan = self.plan(structure, params)
        outputs = []
        for hkl in plan.hkl_list:
            for repeats in plan.repeats:
                for vacuum_per_side in plan.vacuums:
                    vacuum = None if vacuum_per_side == 0.0 else vacuum_per_side
                    try:
                        slab = surface(
                            structure,
                            hkl,
                            repeats,
                            vacuum=vacuum,
                            periodic=bool(params.normal_pbc),
                        )
                    except Exception as exc:
                        raise CardOperationError(
                            "surface-slab-build-failed",
                            "Could not build surface plane {hkl} with {repeats} normal repeats "
                            "and {vacuum} Å vacuum per side: {reason}",
                            hkl=hkl,
                            repeats=repeats,
                            vacuum=vacuum_per_side,
                            reason=str(exc),
                        ) from exc
                    slab.set_positions(wrapped_positions(slab, slab.positions))
                    slab.info["Config_type"] = structure.info.get("Config_type", "")
                    append_config_tag(
                        slab,
                        "Slab("
                        f"hkl=({hkl[0]},{hkl[1]},{hkl[2]}),"
                        f"R={repeats},vac={vacuum_per_side:.6g},"
                        f"pz={int(bool(params.normal_pbc))})",
                    )
                    outputs.append(slab)
        return outputs

    def plan(self, structure, params: RandomSlabParams) -> RandomSlabPlan:
        """Validate one bulk input and return an allocation-free exact plan."""
        if len(structure) == 0:
            raise CardOperationError(
                "surface-slab-empty-input",
                "Surface Slab Scan requires a non-empty bulk structure.",
            )
        cell = np.asarray(structure.cell.array, dtype=float)
        positions = np.asarray(structure.positions, dtype=float)
        if (
            cell.shape != (3, 3)
            or not np.all(np.isfinite(cell))
            or abs(float(np.linalg.det(cell))) <= 1e-12
            or not np.all(np.isfinite(positions))
        ):
            raise CardOperationError(
                "surface-slab-invalid-geometry",
                "Surface Slab Scan requires finite positions and a finite, non-singular 3D cell.",
            )
        if not bool(np.all(np.asarray(structure.pbc, dtype=bool))):
            raise CardOperationError(
                "surface-slab-input-pbc",
                "Surface Slab Scan requires a bulk input periodic along all three cell directions.",
            )

        hkl_list = self.canonical_hkl_list(params.hkl_list)
        repeats = self._inclusive_integer_range(
            params.layer_range,
            code="surface-slab-repeat-range",
            label="Normal equivalent repeats",
            minimum=1,
        )
        vacuums = self._inclusive_float_range(
            params.vacuum_range,
            code="surface-slab-vacuum-range",
            label="Vacuum per side",
            minimum=0.0,
        )
        if not bool(params.normal_pbc) and any(value == 0.0 for value in vacuums):
            raise CardOperationError(
                "surface-slab-nonperiodic-zero-vacuum",
                "A non-periodic surface normal requires positive vacuum per side.",
            )

        max_outputs = self._positive_integer(
            params.max_outputs,
            code="surface-slab-output-limit",
            template="Maximum outputs per input must be a positive integer.",
        )
        max_generated_atoms = self._positive_integer(
            params.max_generated_atoms,
            code="surface-slab-atom-budget",
            template="Generated atom budget per input must be a positive integer.",
        )
        outputs = len(hkl_list) * len(repeats) * len(vacuums)
        if outputs > max_outputs:
            raise CardOperationError(
                "surface-slab-output-limit-exceeded",
                "Surface Slab Scan requests {requested} outputs per input, above the limit of {limit}. "
                "Reduce planes or scan points, or raise the limit deliberately.",
                requested=outputs,
                limit=max_outputs,
            )
        generated_atoms = len(structure) * len(hkl_list) * len(vacuums) * sum(repeats)
        if generated_atoms > max_generated_atoms:
            raise CardOperationError(
                "surface-slab-atom-budget-exceeded",
                "Surface Slab Scan requests {requested} generated atoms per input, above the budget of {budget}. "
                "Reduce planes or normal repeats, or raise the budget deliberately.",
                requested=generated_atoms,
                budget=max_generated_atoms,
            )
        return RandomSlabPlan(
            hkl_list=hkl_list,
            repeats=repeats,
            vacuums=vacuums,
            outputs=outputs,
            min_atoms_per_output=len(structure) * min(repeats),
            max_atoms_per_output=len(structure) * max(repeats),
            generated_atoms=generated_atoms,
            max_outputs=max_outputs,
            max_generated_atoms=max_generated_atoms,
        )

    @classmethod
    def canonical_hkl_list(
        cls, values: Sequence[Sequence[int]]
    ) -> tuple[tuple[int, int, int], ...]:
        """Reduce proportional indices and remove exact duplicates in input order."""
        if isinstance(values, (str, bytes)) or not values:
            raise CardOperationError(
                "surface-slab-empty-planes",
                "Add at least one Miller plane.",
            )
        canonical = []
        seen = set()
        for row in values:
            if isinstance(row, (str, bytes)) or len(row) != 3:
                raise CardOperationError(
                    "surface-slab-invalid-plane",
                    "Each Miller plane must contain exactly three integer indices h, k, and l.",
                )
            hkl = tuple(
                cls._strict_integer(
                    value,
                    code="surface-slab-invalid-plane",
                    template="Each Miller index must be an integer.",
                )
                for value in row
            )
            if hkl == (0, 0, 0):
                raise CardOperationError(
                    "surface-slab-zero-plane",
                    "Miller plane (0, 0, 0) is not defined.",
                )
            divisor = gcd(gcd(abs(hkl[0]), abs(hkl[1])), abs(hkl[2]))
            reduced = tuple(value // divisor for value in hkl)
            if reduced not in seen:
                seen.add(reduced)
                canonical.append(reduced)
        return tuple(canonical)

    @classmethod
    def _inclusive_integer_range(
        cls,
        values: Sequence[int],
        *,
        code: str,
        label: str,
        minimum: int,
    ) -> tuple[int, ...]:
        if isinstance(values, (str, bytes)) or len(values) != 3:
            raise CardOperationError(
                code,
                "{label} must contain start, stop, and step.",
                label=label,
            )
        start, stop, step = (
            cls._strict_integer(value, code=code, template="{label} values must be integers.", label=label)
            for value in values
        )
        if start < minimum or stop < minimum or step <= 0 or start > stop:
            raise CardOperationError(
                code,
                "{label} requires start and stop >= {minimum}, start <= stop, and a positive step.",
                label=label,
                minimum=minimum,
            )
        return tuple(range(start, stop + 1, step))

    @staticmethod
    def _inclusive_float_range(
        values: Sequence[float],
        *,
        code: str,
        label: str,
        minimum: float,
    ) -> tuple[float, ...]:
        if isinstance(values, (str, bytes)) or len(values) != 3:
            raise CardOperationError(
                code,
                "{label} must contain start, stop, and step.",
                label=label,
            )
        try:
            start, stop, step = (float(value) for value in values)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(code, "{label} values must be finite numbers.", label=label) from exc
        if (
            not np.all(np.isfinite([start, stop, step]))
            or start < minimum
            or stop < minimum
            or step <= 0.0
            or start > stop
        ):
            raise CardOperationError(
                code,
                "{label} requires finite start and stop >= {minimum}, start <= stop, and a positive step.",
                label=label,
                minimum=minimum,
            )
        count = int(np.floor((stop - start) / step + 1e-12)) + 1
        return tuple(float(start + index * step) for index in range(count))

    @staticmethod
    def _strict_integer(value, *, code: str, template: str, **values: Any) -> int:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = np.nan
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise CardOperationError(code, template, **values)
        return int(numeric)

    @classmethod
    def _positive_integer(cls, value, *, code: str, template: str) -> int:
        result = cls._strict_integer(value, code=code, template=template)
        if result < 1:
            raise CardOperationError(code, template)
        return result


@dataclass(frozen=True)
class InsertDefectParams:
    """Parameters for interstitial and adsorbate insertion."""

    mode: Literal[0, 1] = 0
    species: str = ""
    insert_count: int = 1
    structure_count: int = 10
    min_distance: float = 1.4
    max_attempts: int = 200
    use_seed: bool = False
    seed: int = 0
    axis: Literal[0, 1, 2] = 2
    offset: float = 1.5


class InsertDefectOperation(StructureOperation):
    """Insert atoms as bulk interstitials or surface adsorbates."""

    @staticmethod
    def _integer(value: Any, *, label: str) -> int:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise CardOperationError(
                'defect.validation',
                'InsertDefect: {label} must be an integer.',
                label=label,
            ) from exc
        if not np.isfinite(numeric) or not numeric.is_integer():
            raise CardOperationError('defect.validation', 'InsertDefect: {label} must be an integer.', label=label)
        return int(numeric)

    @classmethod
    def _positive_integer(cls, value: Any, *, label: str) -> int:
        integer = cls._integer(value, label=label)
        if integer <= 0:
            raise CardOperationError('defect.validation', 'InsertDefect: {label} must be >= 1.', label=label)
        return integer

    @classmethod
    def _validated_settings(
        cls,
        structure,
        params: InsertDefectParams,
    ) -> dict[str, Any]:
        if len(structure) == 0:
            raise ValueError("InsertDefect requires at least one host atom.")

        try:
            mode = cls._integer(params.mode, label="mode")
        except ValueError as exc:
            raise ValueError(
                "InsertDefect: mode must be 0 (Interstitial) or 1 (Adsorption)."
            ) from exc
        if mode not in {0, 1}:
            raise ValueError(
                "InsertDefect: mode must be 0 (Interstitial) or 1 (Adsorption)."
            )

        count = cls._positive_integer(
            params.insert_count,
            label="insert_count",
        )
        structure_count = cls._positive_integer(
            params.structure_count,
            label="structure_count",
        )
        max_attempts = cls._positive_integer(
            params.max_attempts,
            label="max_attempts",
        )

        try:
            min_distance = float(params.min_distance)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "InsertDefect: min_distance must be finite and positive."
            ) from exc
        if not np.isfinite(min_distance) or min_distance <= 0.0:
            raise ValueError(
                "InsertDefect: min_distance must be finite and positive."
            )

        cell = np.asarray(structure.cell.array, dtype=float)
        if (
            cell.shape != (3, 3)
            or not np.all(np.isfinite(cell))
            or abs(float(np.linalg.det(cell))) <= 1e-12
        ):
            raise ValueError(
                "InsertDefect requires a finite, non-singular 3x3 cell."
            )

        try:
            axis = cls._integer(params.axis, label="axis")
        except ValueError as exc:
            raise ValueError(
                "InsertDefect: axis must be 0, 1, or 2."
            ) from exc
        if mode == 1 and axis not in {0, 1, 2}:
            raise ValueError("InsertDefect: axis must be 0, 1, or 2.")

        try:
            offset = float(params.offset)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "InsertDefect: adsorption height must be finite and positive."
            ) from exc
        if mode == 1 and (not np.isfinite(offset) or offset <= 0.0):
            raise ValueError(
                "InsertDefect: adsorption height must be finite and positive."
            )

        species, weights = _parse_insert_species(params.species)

        seed = cls._integer(params.seed, label="seed")
        if params.use_seed and seed < 0:
            raise ValueError("InsertDefect: seed must be >= 0.")
        derived_seed = None
        if params.use_seed:
            derived_seed = derived_structure_seed(seed, structure)

        surface_top_fraction = None
        surface_normal = None
        if mode == 1:
            surface_top_fraction, surface_normal = cls._adsorption_geometry(
                structure.get_positions(),
                cell,
                axis,
            )

        return {
            "mode": mode,
            "count": count,
            "structure_count": structure_count,
            "min_distance": min_distance,
            "max_attempts": max_attempts,
            "species": species,
            "weights": weights,
            "axis": axis,
            "offset": offset,
            "derived_seed": derived_seed,
            "cell": cell,
            "surface_top_fraction": surface_top_fraction,
            "surface_normal": surface_normal,
        }

    @classmethod
    def sampling_summary(
        cls,
        structure,
        params: InsertDefectParams,
    ) -> dict[str, Any]:
        """Validate settings and return resolved values for UI previews."""
        settings = cls._validated_settings(structure, params)
        return {
            key: settings[key]
            for key in (
                "mode",
                "count",
                "structure_count",
                "min_distance",
                "species",
                "weights",
                "axis",
                "offset",
            )
        }

    @invalidate_changed_labels
    def run_structure(self, structure, params: InsertDefectParams) -> list:
        settings = self._validated_settings(structure, params)
        mode = settings["mode"]
        count = settings["count"]
        max_structs = settings["structure_count"]
        min_distance = settings["min_distance"]
        max_attempts = settings["max_attempts"]
        species = settings["species"]
        weights = np.asarray(settings["weights"], dtype=float)
        axis = settings["axis"]
        offset = settings["offset"]

        rng = np.random.default_rng(settings["derived_seed"])
        base_positions = np.asarray(structure.get_positions(), dtype=float)
        cell = settings["cell"]
        pbc = np.asarray(structure.get_pbc(), dtype=bool)

        results = []
        for output_index in range(max_structs):
            new_structure = structure.copy()
            positions_reference = np.array(base_positions, dtype=float)

            for insert_index in range(count):
                success = False
                for _attempt in range(max_attempts):
                    if mode == 0:
                        candidate = self._sample_interstitial(cell, rng=rng)
                    else:
                        candidate = self._sample_adsorbate_from_surface(
                            cell,
                            axis,
                            settings["surface_top_fraction"],
                            settings["surface_normal"],
                            offset,
                            rng=rng,
                        )

                    nearest = self._nearest_distance(
                        candidate,
                        positions_reference,
                        cell=cell,
                        pbc=pbc,
                    )
                    if nearest < min_distance:
                        continue

                    element = str(rng.choice(species, p=weights))
                    new_structure.append(Atom(element, candidate))
                    positions_reference = np.vstack([positions_reference, candidate])
                    success = True
                    break

                if not success:
                    mode_name = "adsorption" if mode == 1 else "interstitial"
                    raise CardOperationError(
                        'defect.run_structure',
                        'InsertDefect: could not place atom {value0} of {count} for output {value2} after {max_attempts} attempts ({mode_name}); reduce the minimum distance or insertion count.',
                        value0=insert_index + 1,
                        count=count,
                        value2=output_index + 1,
                        max_attempts=max_attempts,
                        mode_name=mode_name,
                    )

            mode_tag = "ad" if mode == 1 else "int"
            append_config_tag(new_structure, f"Ins({mode_tag},n={count})")
            results.append(new_structure)
        return results

    @staticmethod
    def _sample_interstitial(cell: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
        frac = rng.random(3)
        return frac @ cell

    @staticmethod
    def _nearest_distance(candidate: np.ndarray, positions: np.ndarray, *, cell: np.ndarray, pbc: np.ndarray) -> float:
        pos = np.asarray(positions, dtype=float)
        if pos.size == 0:
            return float("inf")
        cell_arr = np.asarray(cell, dtype=float)
        pbc_arr = np.asarray(pbc, dtype=bool)
        offdiag = cell_arr.copy()
        np.fill_diagonal(offdiag, 0.0)
        if cell_arr.shape == (3, 3) and np.all(np.isfinite(cell_arr)) and np.allclose(offdiag, 0.0, atol=1e-12):
            lengths = np.diag(cell_arr)
            if np.all(np.abs(lengths[pbc_arr]) > 1e-12):
                delta = pos - np.asarray(candidate, dtype=float).reshape(1, 3)
                for axis in range(3):
                    if pbc_arr[axis]:
                        length = float(lengths[axis])
                        delta[:, axis] -= np.rint(delta[:, axis] / length) * length
                return float(np.sqrt(np.min(np.sum(delta * delta, axis=1))))

        _, dists = geometry.get_distances(candidate, pos, cell=cell_arr, pbc=pbc_arr)
        flat = np.asarray(dists, dtype=float).ravel()
        return float(np.min(flat)) if flat.size else float("inf")

    @staticmethod
    def _adsorption_geometry(
        positions: np.ndarray,
        cell: np.ndarray,
        axis: int,
    ) -> tuple[float, np.ndarray]:
        """Return the upper host plane and true normal for one lattice direction."""
        cell_array = np.asarray(cell, dtype=float)
        inverse_cell = np.linalg.inv(cell_array)
        scaled = np.asarray(positions, dtype=float) @ inverse_cell
        top_frac = scaled[:, axis].max()
        surface_normal = inverse_cell[:, axis]
        normal_length = np.linalg.norm(surface_normal)
        if normal_length <= 1e-12:
            raise CardOperationError(
                "insert_defect.missing_surface_normal",
                "Insert Defect could not determine the adsorption surface normal.",
            )
        return float(top_frac), surface_normal / normal_length

    @staticmethod
    def _sample_adsorbate_from_surface(
        cell: np.ndarray,
        axis: int,
        top_fraction: float,
        surface_normal: np.ndarray,
        offset: float,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample a lateral point at a fixed height above the upper host plane."""
        frac = rng.random(3)
        frac[axis] = top_fraction
        in_plane = frac @ cell
        return in_plane + np.asarray(surface_normal, dtype=float) * offset

    @classmethod
    def _sample_adsorbate(
        cls,
        structure,
        positions: np.ndarray,
        cell: np.ndarray,
        axis: int,
        offset: float,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Compatibility wrapper for sampling above the supplied host positions."""
        del structure
        top_fraction, surface_normal = cls._adsorption_geometry(
            positions,
            cell,
            axis,
        )
        return cls._sample_adsorbate_from_surface(
            cell,
            axis,
            top_fraction,
            surface_normal,
            offset,
            rng=rng,
        )
