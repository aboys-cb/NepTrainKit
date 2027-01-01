"""Validate Show NEP label edits before changing any selected structure."""
import json
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy

import numpy as np

from NepTrainKit.core.prediction_cache import MAGNETIC_FORCE_KEYS
from NepTrainKit.core.structure import Structure


def edit_structure_labels(
    selected_structures: Sequence[Structure],
    remove_tags: Iterable[str],
    new_tag_info: Mapping[str, str],
    rename_map: Mapping[str, str] | None,
) -> set[str]:
    """Apply an edit as one batch and return the affected reference fields."""
    remove_tags = tuple(remove_tags)
    renames = rename_map or {}
    fields = set(remove_tags) | set(new_tag_info) | set(renames) | set(renames.values())
    if fields.intersection({"species", "species_id", "pos"}):
        raise ValueError("Cannot edit species or positions as metadata.")

    additions = {}
    for key, text in new_tag_info.items():
        if text is None or not text.strip():
            continue
        try:
            value = json.loads(text)
            if isinstance(value, list):
                value = np.array(value)
        except json.JSONDecodeError:
            try:
                value = float(text)
            except ValueError:
                value = text.strip()
        additions[key] = value

    # Stage just the metadata and descriptors. Atomic arrays are never mutated here.
    edits = []
    atom_labels = {"force", "forces", "bec", *MAGNETIC_FORCE_KEYS}
    for structure in selected_structures:
        info = structure.additional_fields.copy()
        info.update(deepcopy(additions))
        atoms = structure.atomic_properties.copy()
        props = [prop.copy() for prop in structure.properties]
        for old, new in renames.items():
            if not new or old == new:
                continue
            if old in info:
                info[new] = info.pop(old)
            elif old in atoms:
                atoms[new] = atoms.pop(old)
                props = [prop for prop in props if prop["name"] != new]
                for prop in props:
                    if prop["name"] == old:
                        prop["name"] = new
        for key in remove_tags:
            if key in info:
                del info[key]
            elif key in atoms:
                del atoms[key]
                props = [prop for prop in props if prop["name"] != key]

        for key in fields.intersection({"energy", "energy_original", "stress", "virial"}):
            if key in atoms:
                raise ValueError(f"{key} must be a structure label.")
            if key in info and key in ("stress", "virial"):
                value = info[key]
                if isinstance(value, str):
                    value = value.replace(",", " ").split()
                info[key] = np.asarray(value, dtype=np.float64).reshape(-1)
        Structure._validate_reference_labels(info)
        for key in fields.intersection(atom_labels):
            if key in info:
                raise ValueError(f"{key} must be an atomic property.")
            if key in atoms:
                values = np.asarray(atoms[key])
                width = 9 if key == "bec" else 3
                if values.shape != (len(structure), width) or values.dtype.kind not in "fiu":
                    raise ValueError(f"{key} requires {width} numeric components per atom.")
        edits.append((structure, info, atoms, props))

    for structure, info, atoms, props in edits:
        structure.additional_fields = info
        structure.atomic_properties = atoms
        structure.properties = props

    if "forces" in fields:
        fields.add("force")
    if fields.intersection(MAGNETIC_FORCE_KEYS):
        fields.add("mforce")
    if fields.intersection({"virial", "stress"}):
        fields.update(("virial", "stress"))
    return fields
