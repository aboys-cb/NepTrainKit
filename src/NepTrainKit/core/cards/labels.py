"""Reference labels are valid only for the physical state that was labelled."""

from functools import wraps

import numpy as np

SPECIES_DEPENDENT_STATE_KEYS = (
    "spin",
    "initial_magmoms",
    "initial_charges",
)

SWAP_ATOM_STATE_KEYS = (
    "spin",
    "initial_magmoms",
    "initial_charges",
    "masses",
)


def clear_reference_labels(atoms):
    atoms.calc = None
    for key in (
        "energy", "free_energy", "virial", "stress", "dipole", "magmom",
        "force", "forces", "force_mag", "mforce", "energies", "atomic_energy",
        "magmoms", "charges", "bec", "born_effective_charges", "spin_tangent",
    ):
        atoms.info.pop(key, None)
        atoms.arrays.pop(key, None)


def invalidate_species_change_labels(
    atoms,
    *,
    clear_species_initialization: bool = True,
):
    """Drop reference labels and stale species-bound per-atom initial states.

    By default ``clear_species_initialization`` is ``True`` so mutating an
    atom's chemical identity never leaves behind stale magnetic moments or
    initial charges belonging to the previous element.
    """
    clear_reference_labels(atoms)
    if clear_species_initialization:
        for key in SPECIES_DEPENDENT_STATE_KEYS:
            atoms.arrays.pop(key, None)
    return atoms


def swap_atoms_with_state(
    atoms,
    left_indices,
    right_indices,
    *,
    clear_labels: bool = True,
) -> bool:
    """Swap atom species together with their atom-bound per-atom state arrays.

    Moves chemical identity (``numbers``) and present atom-bound state arrays
    (``spin``, ``initial_magmoms``, ``initial_charges``, ``masses``) between
    corresponding ``left_indices`` and ``right_indices`` while keeping
    site-bound metadata (such as ``group`` or ``tags``) on the original sites.
    When the physical state changes and ``clear_labels`` is ``True``, stale
    reference labels are cleared without discarding the swapped states.
    """
    left = np.asarray(left_indices, dtype=int).reshape(-1)
    right = np.asarray(right_indices, dtype=int).reshape(-1)
    if left.size != right.size:
        raise ValueError("left_indices and right_indices length mismatch")
    if left.size == 0:
        return False

    atom_count = len(atoms)
    if (
        np.any(left < 0)
        or np.any(left >= atom_count)
        or np.any(right < 0)
        or np.any(right >= atom_count)
    ):
        raise IndexError("atom index out of range")

    numbers_before = np.array(atoms.numbers, copy=True)
    state_before = {
        name: np.array(atoms.arrays[name], copy=True)
        for name in SWAP_ATOM_STATE_KEYS
        if name in atoms.arrays and atoms.arrays[name] is not None
    }

    numbers = np.array(atoms.arrays["numbers"], copy=True)
    state_arrays = {
        name: np.array(values, copy=True)
        for name, values in state_before.items()
    }

    left_list = left.tolist()
    right_list = right.tolist()
    if len(set(left_list) | set(right_list)) == 2 * len(left_list):
        old_numbers = numbers[left].copy()
        numbers[left] = numbers[right]
        numbers[right] = old_numbers
        for values in state_arrays.values():
            old_values = values[left].copy()
            values[left] = values[right]
            values[right] = old_values
    else:
        for li, ri in zip(left_list, right_list):
            if li == ri:
                continue
            numbers[li], numbers[ri] = numbers[ri], numbers[li]
            for values in state_arrays.values():
                tmp = (
                    values[li].copy()
                    if isinstance(values[li], np.ndarray)
                    else values[li]
                )
                values[li] = values[ri]
                values[ri] = tmp

    changed = not np.array_equal(numbers, numbers_before) or any(
        not np.array_equal(state_arrays[name], state_before[name], equal_nan=True)
        for name in state_arrays
    )
    if not changed:
        return False

    atoms.arrays["numbers"] = numbers
    for name, values in state_arrays.items():
        atoms.arrays[name] = values
    if clear_labels:
        invalidate_species_change_labels(atoms, clear_species_initialization=False)
    return True


def _physical_state(atoms):
    return (atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc,
            atoms.arrays.get("spin", atoms.arrays.get("initial_magmoms")),
            atoms.arrays.get("initial_charges"))


def invalidate_changed_labels(run_structure):
    """Preserve labels for no-ops; drop them after geometry/species/spin changes."""
    @wraps(run_structure)
    def run(self, structure, params):
        before = tuple(None if value is None else np.array(value, copy=True)
                       for value in _physical_state(structure))
        outputs = run_structure(self, structure, params)
        for atoms in outputs:
            same = all(
                (old is None and new is None)
                or (old is not None and new is not None and np.array_equal(old, new, equal_nan=True))
                for old, new in zip(before, _physical_state(atoms))
            )
            if not same:
                clear_reference_labels(atoms)
        return outputs
    return run
