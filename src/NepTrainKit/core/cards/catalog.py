"""Machine-readable catalog of Make Dataset cards and parameter contracts.

This module is pure Python with zero Qt dependencies and lazy-loads card
parameter modules only for the cards actually requested by a catalog query.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import types
import typing
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

from .params import (
    extract_literal_choices,
    get_params_bounds_metadata,
    get_params_choices_metadata,
    has_legacy_migration,
)

__all__ = [
    "CARD_CATALOG_SCHEMA_VERSION",
    "CARD_DESCRIPTION_METADATA",
    "FIELD_UNIT_METADATA",
    "NON_DISCOVERABLE_CARDS",
    "VALID_CARD_KINDS",
    "build_card_catalog",
    "format_card_catalog_text",
]

CARD_CATALOG_SCHEMA_VERSION = 1
VALID_CARD_KINDS = ("structure", "dataset", "generator", "group", "fork")

#: Compatibility-only cards hidden from new-card discovery in the UI
#: (``discoverable = False``); kept loadable for legacy workflows.
NON_DISCOVERABLE_CARDS: frozenset[str] = frozenset(
    {
        "StackingFaultCard",
        "SpinSpiralCard",
        "SmallAngleSpinTiltCard",
    }
)

#: Curated headless card descriptions and cross-card contract notes keyed by
#: registered card class name. Kept concise for CLI, MCP, and AI L1 prompts.
CARD_DESCRIPTION_METADATA: dict[str, str] = {
    "BainPathCard": (
        "Generate Bain/tetragonal distortion paths along a selected lattice vector "
        "(constant volume, shape-volume grid, or free tetragonal axis)."
    ),
    "CellScalingCard": (
        "Generate stochastic lattice length and optional angle perturbations around each input cell."
    ),
    "CellStrainCard": (
        "Scan de-duplicated normal-strain paths/grids along lattice vectors a, b, c "
        "(supports isotropic, uniaxial, biaxial, triaxial, or unique X/Y/Z axis letters such as 'XY')."
    ),
    "CompositionGradientCard": (
        "Assign a spatial composition transition across equal-count site bins ordered along lattice a, b, or c."
    ),
    "CompositionSweepCard": (
        "Plan unique binary-to-quinary target compositions. Writes Comp(...) tags to Config_type only "
        "(does not mutate species); pair downstream with RandomOccupancyCard(source='Auto (Comp tag)')."
    ),
    "ConditionalReplaceCard": (
        "Replace matching target atoms inside a Cartesian coordinate condition with specified elements "
        "using independent random assignment (mode=0) or exact overall ratios (mode=1)."
    ),
    "CorrelatedRandomSpinCard": (
        "Generate spatially correlated non-collinear magnetic moments from an exponential or "
        "squared-exponential distance covariance field."
    ),
    "CrystalPrototypeBuilderCard": (
        "Generator card (no input needed): build periodic single-element FCC, BCC, HCP, or FCC (111) "
        "base cells; follow with SuperCellCard when supercell expansion is needed."
    ),
    "FPSFilterDataCard": (
        "Dataset filter: select a representative subset in NEP descriptor space (global, element_set, "
        "or physics coverage). Set nep_path='bundled:nep89' for portable headless workflows."
    ),
    "FiniteCellAlloyOccupancyCard": (
        "Generate integer-authoritative finite-cell alloy occupancies with optional sublattice site_rules; "
        "pairs upstream with OrderedAlloyPrototypeCard + SuperCellCard."
    ),
    "FoldedHelixCard": (
        "Assign symmetric clockwise-then-counterclockwise layered helical magnetic moments along a layer axis."
    ),
    "GeometryFilterCard": (
        "Dataset filter: reject empty, non-finite, close-contact, or out-of-range volume/atom or density structures."
    ),
    "GroupLabelCard": (
        "Detect atomic planes along an (hkl) normal and write alternating A/B labels into atoms.arrays['group'] "
        "for downstream MagneticOrderCard(afm_mode='group_ab'), LocalMagneticResponseCard, doping, or vacancy cards."
    ),
    "InsertDefectCard": (
        "Sample random bulk interstitials (mode=0) or upper-surface adsorbates (mode=1) "
        "respecting a minimum-distance cutoff."
    ),
    "InterfaceLayerMixCard": (
        "Locate a bilayer interface along a lattice axis and exchange unlike species across adjacent layers "
        "while preserving total composition."
    ),
    "LayerCopyCard": (
        "Build a multilayer stack along Cartesian z using a surface gap (or legacy translation), "
        "optionally applying a z-warp to each copied slab."
    ),
    "LocalMagneticResponseCard": (
        "Build complete local spin-rotation (single-spin, atom-pair, group-pair) or moment-magnitude response "
        "scan groups with manifest lineage. Pair upstream with GroupLabelCard for Group pair canting."
    ),
    "LocalSolvationCard": (
        "Place solvent molecules in a local shell around selected host atoms with collision checks "
        "and optional flexible solvent conformers."
    ),
    "MagneticMomentRotationCard": (
        "Perturb existing non-zero magnetic moments within an angular cap and optionally scale magnitudes."
    ),
    "MagneticOrderCard": (
        "Generate FM, AFM, and random PM initial spin states from element moments without changing positions "
        "or species. When afm_mode='group_ab', requires atoms.arrays['group'] (pair upstream with GroupLabelCard)."
    ),
    "MagnetoelasticResponseCard": (
        "Combine a lattice deformation scan (volume, uniaxial, biaxial, symmetric shear, or Bain) "
        "with a local spin-rotation scan at every lattice point."
    ),
    "OrderedAlloyPrototypeCard": (
        "Generator card (no input needed): build unexpanded A1, A2, A3, L12, B2, or L10 base cells with "
        "sublattice A/B labels; follow with SuperCellCard and FiniteCellAlloyOccupancyCard."
    ),
    "OrganicMolConfigPBCCard": (
        "Detect rotatable molecular bonds and generate torsion-guarded conformers with optional coordinate noise."
    ),
    "PerturbCard": (
        "Apply random atomic displacements within a uniform or per-element radial distance limit (Å), "
        "with optional rigid organic-cluster preservation."
    ),
    "RandomDopingCard": (
        "Perform rule-based random atomic substitutions by atomic percent, mass percent, or integer count, "
        "optionally scoped to existing atoms.arrays['group'] labels."
    ),
    "RandomOccupancyCard": (
        "Assign alloy species to all or grouped sites from a target composition. Pairs upstream with "
        "CompositionSweepCard when source='Auto (Comp tag)', or uses an explicit manual composition."
    ),
    "RandomPackingCard": (
        "Rebuild all atoms inside each input cell from input or manual integer composition "
        "under global and pair minimum-distance constraints."
    ),
    "RandomSlabCard": (
        "Cut deterministic surface slabs from a 3D-periodic bulk cell across an explicit Miller-plane list, "
        "layer-count range, and vacuum range."
    ),
    "RandomVacancyCard": (
        "Remove randomly selected sites using element, optional atoms.arrays['group'], and count rules."
    ),
    "SOCTextureResponseCard": (
        "Build complete global-anisotropy or commensurate finite-q spiral/cycloidal texture response scan "
        "groups (generating spin directions or rotating existing input moments)."
    ),
    "SetMagneticMomentsCard": (
        "Set or convert magnetic moments into collinear scalar or non-collinear 3D vector form "
        "from existing moments, an element map, or a constant magnitude."
    ),
    "ShearAngleCard": (
        "Scan lattice alpha, beta, and gamma angle increments while keeping lattice-vector lengths fixed."
    ),
    "ShearMatrixCard": (
        "Scan symmetric strain tensor or simple shear matrix components in Cartesian coordinates."
    ),
    "SmallAngleSpinTiltCard": (
        "Deprecated compatibility card (discoverable=False; use LocalMagneticResponseCard or "
        "SOCTextureResponseCard instead). Generates deterministic small-angle spin-canting scans."
    ),
    "SolventBoxFillCard": (
        "Fill an existing periodic cell with solvent molecules by fixed count or nominal pure-solvent density "
        "while rejecting short contacts."
    ),
    "SpinDisorderCard": (
        "For each requested fraction, randomly flip, randomize, or cone-deflect existing non-zero magnetic moments."
    ),
    "SpinSpiralCard": (
        "Deprecated compatibility card (discoverable=False; use SOCTextureResponseCard instead). "
        "Assigns 1D helical or conical spiral magnetic moments."
    ),
    "StackingFaultCard": (
        "Deprecated compatibility card (discoverable=False; use StrictGSFEPathCard instead). "
        "Shifts one side of a projected cut along an automatic direction; retained only for legacy workflows."
    ),
    "StrictGSFEPathCard": (
        "Shift atoms above an interlayer cut along an explicit in-plane slip_uvw direction on plane_hkl "
        "to generate an unrelaxed generalized stacking-fault energy (GSFE) path."
    ),
    "SuperCellCard": (
        "Expand input cells along lattice vectors by explicit factors (scale), target lengths (cell), "
        "or an atom budget (max_atoms). Prefer output_mode='single' unless intentionally enumerating sizes."
    ),
    "VacancyDefectCard": (
        "Delete randomly sampled sites across all elements using an overall vacancy count or fraction."
    ),
    "VibrationModePerturbCard": (
        "Displace structures along stored vibrational/phonon modes using random sampling or an explicit coefficient table."
    ),
}

#: Physical-unit metadata keyed by ``(params_class_name, field_name)``.
#: Dimensionless counts, flags, fractions, and ratios intentionally stay ``None``.
FIELD_UNIT_METADATA: dict[tuple[str, str], str] = {
    ("PerturbParams", "max_distance"): "Å",
    ("PerturbParams", "element_scalings"): "Å",
    ("SuperCellParams", "target_cell"): "Å",
    ("CellStrainParams", "x_range"): "%",
    ("CellStrainParams", "y_range"): "%",
    ("CellStrainParams", "z_range"): "%",
    ("ShearMatrixParams", "xy_range"): "%",
    ("ShearMatrixParams", "yz_range"): "%",
    ("ShearMatrixParams", "xz_range"): "%",
    ("ShearAngleParams", "alpha_range"): "°",
    ("ShearAngleParams", "beta_range"): "°",
    ("ShearAngleParams", "gamma_range"): "°",
    ("GeometryFilterParams", "min_pair_distance"): "Å",
    ("GeometryFilterParams", "min_volume_per_atom"): "Å³/atom",
    ("GeometryFilterParams", "max_volume_per_atom"): "Å³/atom",
    ("GeometryFilterParams", "min_density"): "g/cm³",
    ("GeometryFilterParams", "max_density"): "g/cm³",
    ("RandomSlabParams", "vacuum_range"): "Å",
    ("InsertDefectParams", "min_distance"): "Å",
    ("InsertDefectParams", "offset"): "Å",
    ("CrystalPrototypeBuilderParams", "a_range"): "Å",
    ("OrderedAlloyPrototypeParams", "a_range"): "Å",
    ("InterfaceLayerMixParams", "layer_tolerance"): "Å",
    ("GroupLabelParams", "layer_tolerance"): "Å",
    ("LayerCopyParams", "z_range"): "Å",
    ("LayerCopyParams", "extra_vacuum"): "Å",
    ("LayerCopyParams", "distance"): "Å",
    ("LayerCopyParams", "dz_expr"): "Å",
    ("RandomPackingParams", "min_distance"): "Å",
    ("RandomPackingParams", "pair_min_distances"): "Å",
    ("OrganicMolConfigPBCParams", "torsion_range_deg"): "°",
    ("OrganicMolConfigPBCParams", "gaussian_sigma"): "Å",
    ("OrganicMolConfigPBCParams", "nonpbc_box_size"): "Å",
    ("OrganicMolConfigPBCParams", "bo_c_const"): "Å",
    ("LocalSolvationParams", "z_range"): "Å",
    ("LocalSolvationParams", "shell"): "Å",
    ("LocalSolvationParams", "min_distance"): "Å",
    ("LocalSolvationParams", "box_size"): "Å",
    ("LocalSolvationParams", "box_padding"): "Å",
    ("LocalSolvationParams", "min_box"): "Å",
    ("LocalSolvationParams", "flex_torsion_range"): "°",
    ("LocalSolvationParams", "flex_gaussian_sigma"): "Å",
    ("SolventBoxFillParams", "density"): "g/cm³",
    ("SolventBoxFillParams", "min_distance"): "Å",
    ("SolventBoxFillParams", "flex_torsion_range"): "°",
    ("SolventBoxFillParams", "flex_gaussian_sigma"): "Å",
    ("MagneticMomentRotationParams", "max_angle"): "°",
    ("SetMagneticMomentsParams", "magmom_map"): "μB",
    ("SetMagneticMomentsParams", "default_moment"): "μB",
    ("SetMagneticMomentsParams", "constant_moment"): "μB",
    ("MagneticOrderParams", "magmom_map"): "μB",
    ("MagneticOrderParams", "default_moment"): "μB",
    ("MagneticOrderParams", "pm_cone_angle"): "°",
    ("SpinSpiralParams", "period_range"): "Å",
    ("SpinSpiralParams", "angle_gradient_range"): "°/Å",
    ("SpinSpiralParams", "phase_range"): "°",
    ("SpinSpiralParams", "layer_tolerance"): "Å",
    ("SpinSpiralParams", "magmom_map"): "μB",
    ("SpinSpiralParams", "default_moment"): "μB",
    ("SmallAngleSpinTiltParams", "pair_shell_tolerance"): "Å",
    ("SmallAngleSpinTiltParams", "bond_filter_tolerance"): "°",
    ("SmallAngleSpinTiltParams", "angle_list"): "°",
    ("SmallAngleSpinTiltParams", "magmom_map"): "μB",
    ("SmallAngleSpinTiltParams", "default_moment"): "μB",
    ("SpinDisorderParams", "cone_angle"): "°",
    ("SpinDisorderParams", "magmom_map"): "μB",
    ("SpinDisorderParams", "default_moment"): "μB",
    ("CorrelatedRandomSpinParams", "correlation_length"): "Å",
    ("CorrelatedRandomSpinParams", "cone_angle"): "°",
    ("CorrelatedRandomSpinParams", "magmom_map"): "μB",
    ("CorrelatedRandomSpinParams", "default_moment"): "μB",
    ("FoldedHelixParams", "layer_tolerance"): "Å",
    ("FoldedHelixParams", "angle_step_range"): "°",
    ("FoldedHelixParams", "phase_range"): "°",
    ("FoldedHelixParams", "magmom_map"): "μB",
    ("FoldedHelixParams", "default_moment"): "μB",
    ("LocalMagneticResponseParams", "coordinate_scan_deg"): "°",
    ("LocalMagneticResponseParams", "pair_shell_tolerance"): "Å",
    ("LocalMagneticResponseParams", "bond_filter_tolerance"): "°",
    ("TextureMagneticResponseParams", "q_vector_cart"): "Å⁻¹",
    ("TextureMagneticResponseParams", "phase_deg"): "°",
    ("MagnetoelasticResponseParams", "spin_scan_deg"): "°",
}

_CONTAINER_SPECS: dict[str, dict[str, Any]] = {
    "CardGroup": {
        "card_class": "CardGroup",
        "kind": "group",
        "requires_input": None,
        "is_container": True,
        "discoverable": True,
        "params_class": None,
        "supports_legacy_migration": False,
        "description": (
            "Feeds one shared input to every enabled child card and merges outputs, "
            "optionally through a post-merge dataset filter card."
        ),
        "fields": [
            {
                "name": "card_list",
                "type": "list[CardEntry]",
                "required": False,
                "default": [],
                "choices": None,
                "bounds": None,
                "unit": None,
            },
            {
                "name": "filter_card",
                "type": "CardEntry | None",
                "required": False,
                "default": None,
                "choices": None,
                "bounds": {"allowed_kinds": ["dataset"]},
                "unit": None,
            },
        ],
    },
    "WorkflowFork": {
        "card_class": "WorkflowFork",
        "kind": "fork",
        "requires_input": None,
        "is_container": True,
        "discoverable": True,
        "params_class": None,
        "supports_legacy_migration": False,
        "description": (
            "Splits execution into up to 3 independent branches; merges outputs only "
            "when merge=True (an unmerged fork must be the final workflow node)."
        ),
        "fields": [
            {
                "name": "merge",
                "type": "bool",
                "required": False,
                "default": False,
                "choices": None,
                "bounds": None,
                "unit": None,
            },
            {
                "name": "branches",
                "type": "list[ForkBranch]",
                "required": False,
                "default": [],
                "choices": None,
                "bounds": {"max_length": 3},
                "unit": None,
            },
        ],
    },
}


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


def _extract_literal_choices(hint: Any) -> list[Any] | None:
    extracted = extract_literal_choices(hint)
    if extracted is None:
        return None
    return [_json_value(option) for option in extracted]


def _format_type_hint(hint: Any) -> str:
    if hint is None or hint is type(None):
        return "None"
    if hint is Any:
        return "Any"
    if isinstance(hint, str):
        return hint

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin is typing.Literal:
        inner = ", ".join(repr(option) for option in args)
        return f"Literal[{inner}]"
    if origin in (typing.Union, types.UnionType):
        return " | ".join(_format_type_hint(arg) for arg in args)
    if origin is tuple:
        if not args:
            return "tuple"
        if len(args) == 2 and args[1] is Ellipsis:
            return f"tuple[{_format_type_hint(args[0])}, ...]"
        return f"tuple[{', '.join(_format_type_hint(arg) for arg in args)}]"
    if origin is list:
        if not args:
            return "list"
        return f"list[{_format_type_hint(args[0])}]"
    if origin is dict:
        if not args:
            return "dict"
        return f"dict[{_format_type_hint(args[0])}, {_format_type_hint(args[1])}]"
    if origin in (collections.abc.Sequence, collections.abc.MutableSequence):
        label = "Sequence" if origin is collections.abc.Sequence else "MutableSequence"
        if not args:
            return label
        return f"{label}[{_format_type_hint(args[0])}]"
    if origin in (collections.abc.Mapping, collections.abc.MutableMapping):
        label = "Mapping" if origin is collections.abc.Mapping else "MutableMapping"
        if not args:
            return label
        return f"{label}[{_format_type_hint(args[0])}, {_format_type_hint(args[1])}]"
    if isinstance(hint, type):
        return hint.__name__
    return str(hint).replace("typing.", "")


def _first_doc_line(obj: Any) -> str:
    doc = getattr(obj, "__doc__", None)
    if not isinstance(doc, str):
        return ""
    for line in doc.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return ""


def _describe_registered_card(
    card_class: str,
    entry: tuple[str, str, str, str, str],
) -> dict[str, Any]:
    _op_module, _op_name, params_module, params_name, kind = entry
    params_type = getattr(import_module(params_module), params_name)
    try:
        hints = typing.get_type_hints(params_type)
    except Exception:  # noqa: BLE001 - fall back to raw annotations if unresolved
        hints = {}

    bounds_map = get_params_bounds_metadata(params_name)
    static_choices_map = get_params_choices_metadata(params_name)

    field_entries: list[dict[str, Any]] = []
    for dc_field in dataclasses.fields(params_type):
        hint = hints.get(dc_field.name, dc_field.type)
        if dc_field.default is not dataclasses.MISSING:
            required = False
            default_value = _json_value(dc_field.default)
        elif dc_field.default_factory is not dataclasses.MISSING:
            required = False
            default_value = _json_value(dc_field.default_factory())
        else:
            required = True
            default_value = None

        choices = _extract_literal_choices(hint)
        if choices is None and dc_field.name in static_choices_map:
            choices = [_json_value(item) for item in static_choices_map[dc_field.name]]

        bounds = bounds_map.get(dc_field.name)
        unit = FIELD_UNIT_METADATA.get((params_name, dc_field.name))

        field_entries.append(
            {
                "name": dc_field.name,
                "type": _format_type_hint(hint),
                "required": required,
                "default": default_value,
                "choices": choices,
                "bounds": bounds,
                "unit": unit,
            }
        )

    return {
        "card_class": card_class,
        "kind": kind,
        "requires_input": kind != "generator",
        "is_container": False,
        "discoverable": card_class not in NON_DISCOVERABLE_CARDS,
        "params_class": params_name,
        "supports_legacy_migration": has_legacy_migration(params_name),
        "description": CARD_DESCRIPTION_METADATA.get(card_class) or _first_doc_line(params_type),
        "fields": field_entries,
    }


def _copy_container_spec(card_class: str) -> dict[str, Any]:
    spec = _CONTAINER_SPECS[card_class]
    return {
        **spec,
        "fields": [
            {
                **item,
                "default": _json_value(item["default"]),
                "bounds": (
                    {
                        key: _json_value(val)
                        for key, val in item["bounds"].items()
                    }
                    if isinstance(item.get("bounds"), dict)
                    else item.get("bounds")
                ),
            }
            for item in spec["fields"]
        ],
    }


def build_card_catalog(
    *,
    cards: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export the machine-readable Make Dataset card catalog.

    Parameters
    ----------
    cards : Sequence[str] | None, optional
        Optional subset of card class names (e.g. ``["SuperCellCard", "CardGroup"]``).
        Only modules required by the selected cards are imported.
    kinds : Sequence[str] | None, optional
        Optional subset of card kinds (``structure``, ``dataset``, ``generator``,
        ``group``, ``fork``).

    Returns
    -------
    dict[str, Any]
        Versioned catalog dictionary ready for ``json.dumps``.
    """
    from NepTrainKit.core.workflow import CARD_REGISTRY, CONTAINER_CARDS

    known_cards = set(CARD_REGISTRY) | set(CONTAINER_CARDS)

    requested_cards: list[str] = []
    if cards is not None:
        seen_cards: set[str] = set()
        for raw_name in cards:
            name = str(raw_name).strip()
            if not name:
                continue
            if name not in known_cards:
                raise ValueError(
                    f"unknown card class: {name!r}; run 'nepkit cards' to list valid cards"
                )
            if name not in seen_cards:
                seen_cards.add(name)
                requested_cards.append(name)

    requested_kinds: list[str] = []
    if kinds is not None:
        seen_kinds: set[str] = set()
        for raw_kind in kinds:
            kind = str(raw_kind).strip().lower()
            if not kind:
                continue
            if kind not in VALID_CARD_KINDS:
                expected = ", ".join(VALID_CARD_KINDS)
                raise ValueError(
                    f"unknown card kind: {kind!r}; expected one of: {expected}"
                )
            if kind not in seen_kinds:
                seen_kinds.add(kind)
                requested_kinds.append(kind)

    card_filter = set(requested_cards) if requested_cards else None
    kind_filter = set(requested_kinds) if requested_kinds else None

    entries: list[dict[str, Any]] = []
    for card_class in sorted(known_cards):
        if card_filter is not None and card_class not in card_filter:
            continue
        if card_class in CONTAINER_CARDS:
            kind = _CONTAINER_SPECS[card_class]["kind"]
            if kind_filter is not None and kind not in kind_filter:
                continue
            entries.append(_copy_container_spec(card_class))
        else:
            reg_entry = CARD_REGISTRY[card_class]
            kind = reg_entry[4]
            if kind_filter is not None and kind not in kind_filter:
                continue
            entries.append(_describe_registered_card(card_class, reg_entry))

    return {
        "schema_version": CARD_CATALOG_SCHEMA_VERSION,
        "workflow_schema": 2,
        "card_count": len(entries),
        "total_registered_cards": len(CARD_REGISTRY) + len(CONTAINER_CARDS),
        "filters": {
            "cards": requested_cards,
            "kinds": requested_kinds,
        },
        "cards": entries,
    }


def _ascii_unit(unit: str) -> str:
    return (
        unit.replace("Å³/atom", "A^3/atom")
        .replace("Å⁻¹", "A^-1")
        .replace("Å", "A")
        .replace("μB", "uB")
        .replace("°", "deg")
        .replace("g/cm³", "g/cm^3")
    )


def _ascii_text(text: str) -> str:
    return (
        _ascii_unit(str(text))
        .replace("→", "->")
        .replace("–", "-")
        .replace("—", "-")
        .encode("ascii", errors="replace")
        .decode("ascii")
    )


def _style_catalog(text: str, code: str, *, color: bool) -> str:
    if not color or not code:
        return text
    return f"\033[{code}m{text}\033[0m"


def _truncate_line(text: str, max_len: int = 72) -> str:
    clean = " ".join(_ascii_text(text).split())
    for prefix in (
        "Generator card (no input needed): ",
        "Dataset filter: ",
        "Deprecated compatibility card ",
    ):
        if clean.startswith(prefix):
            rest = clean[len(prefix) :].strip()
            if prefix.startswith("Deprecated"):
                clean = "Deprecated " + rest
            elif rest:
                clean = rest[0].upper() + rest[1:]
            break
    if len(clean) <= max_len:
        return clean
    clipped = clean[: max_len - 3]
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:-") + "..."


def _format_num(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _format_human_type(raw_type: str, unit: str | None) -> str:
    t = str(raw_type or "any").strip()
    if t.startswith("Optional[Literal[") and t.endswith("]]"):
        t = "choice | None"
    elif t.startswith("Literal[") and t.endswith("]"):
        t = "choice"
    elif t == "tuple[int, int, int]":
        t = "int[3]"
    elif t == "tuple[float, float, float]":
        t = "float[3]"
    elif t == "tuple[bool, bool, bool]":
        t = "bool[3]"
    elif t == "tuple[float, float]":
        t = "float[2]"
    elif t == "tuple[int, int]":
        t = "int[2]"
    if unit:
        t = f"{t} ({_ascii_unit(str(unit))})"
    return _ascii_text(t)


def _format_bounds_human(bounds: Any) -> str:
    if not isinstance(bounds, Mapping) or not bounds:
        return ""
    kind = bounds.get("kind")
    parts: list[str] = []

    if kind == "triplet":
        parts.append("[start, stop, step]")
        if "start_gt" in bounds:
            parts.append(f"start > {_format_num(bounds['start_gt'])}")
        if "start_min" in bounds:
            parts.append(f"start >= {_format_num(bounds['start_min'])}")
        if "step_gt" in bounds:
            parts.append(f"step > {_format_num(bounds['step_gt'])}")
    elif kind == "pair":
        parts.append("[min, max]")
        if "low_min" in bounds:
            parts.append(f"min >= {_format_num(bounds['low_min'])}")
        if bounds.get("ordered"):
            parts.append("min <= max")
    elif kind in {"vec3", "vec3_int", "vec3_float"}:
        label = {"vec3_int": "3 ints", "vec3_float": "3 floats", "vec3": "3 values"}[str(kind)]
        parts.append(label)
        if "item_min" in bounds:
            parts.append(f"each >= {_format_num(bounds['item_min'])}")
        if "item_gt" in bounds:
            parts.append(f"each > {_format_num(bounds['item_gt'])}")
    elif kind == "mapping":
        parts.append("map")
        if "value_min" in bounds:
            parts.append(f"values >= {_format_num(bounds['value_min'])}")
    else:
        if "length" in bounds:
            parts.append(f"len={bounds['length']}")
        if "min_length" in bounds and "max_length" in bounds:
            parts.append(f"len {bounds['min_length']}..{bounds['max_length']}")
        elif "min_length" in bounds:
            parts.append(f"len >= {bounds['min_length']}")
        elif "max_length" in bounds:
            parts.append(f"len <= {bounds['max_length']}")

    if "min" in bounds and "max" in bounds:
        parts.append(f"{_format_num(bounds['min'])}..{_format_num(bounds['max'])}")
    else:
        if "min" in bounds:
            parts.append(f">= {_format_num(bounds['min'])}")
        if "gt" in bounds:
            parts.append(f"> {_format_num(bounds['gt'])}")
        if "max" in bounds:
            parts.append(f"<= {_format_num(bounds['max'])}")

    if "item_min" in bounds and kind not in {"vec3", "vec3_int", "vec3_float"}:
        parts.append(f"each >= {_format_num(bounds['item_min'])}")
    if "item_gt" in bounds and kind not in {"vec3", "vec3_int", "vec3_float"}:
        parts.append(f"each > {_format_num(bounds['item_gt'])}")
    if "item_kind" in bounds:
        parts.append(f"item={bounds['item_kind']}")
    if "allowed_kinds" in bounds:
        allowed = ", ".join(str(x) for x in bounds["allowed_kinds"])
        parts.append(f"kinds: {allowed}")
    if "named_modes" in bounds:
        modes = ", ".join(str(x) for x in bounds["named_modes"])
        parts.append(f"or {modes}")
    if "lte_when_positive" in bounds:
        parts.append(f"<= {bounds['lte_when_positive']} when > 0")
    if bounds.get("nonzero"):
        parts.append("non-zero")
    if bounds.get("non_empty"):
        parts.append("non-empty")
    if "pattern" in bounds:
        parts.append(f"pattern: {bounds['pattern']}")

    return _ascii_text(", ".join(parts))


def _format_default_human(field_info: Mapping[str, Any]) -> str:
    if field_info.get("required"):
        return "REQUIRED"
    default = field_info.get("default")
    return f"default={_ascii_text(repr(default))}"


def format_card_catalog_text(
    catalog: Mapping[str, Any],
    *,
    detailed: bool = False,
    color: bool = False,
) -> str:
    """Format a catalog dictionary for human-readable CLI output (ASCII-safe)."""
    cards = list(catalog.get("cards", ()))
    total_registered = int(catalog.get("total_registered_cards", len(cards)))

    if not cards:
        return f"Make Dataset Cards: 0 matching (total registered: {total_registered})\n(no matching cards)"

    if not detailed:
        header = (
            f"Make Dataset Cards ({len(cards)} registered)"
            if len(cards) == total_registered
            else f"Make Dataset Cards ({len(cards)} matching of {total_registered} registered)"
        )
        lines: list[str] = [_style_catalog(header, "1", color=color)]

        sections = (
            ("Generators", "create structures without input", ("generator",)),
            ("Structure Transforms", "transform each input structure", ("structure",)),
            ("Dataset Filters", "filter or sample across the full dataset", ("dataset",)),
            ("Workflow Containers", "branch or group cards in parallel", ("group", "fork")),
        )
        all_labels = [
            f"{item['card_class']} [legacy]"
            if item.get("discoverable") is False
            else str(item["card_class"])
            for item in cards
        ]
        width_name = max(len(lbl) for lbl in all_labels)

        for title, subtitle, kind_group in sections:
            group_items = [item for item in cards if item.get("kind") in kind_group]
            if not group_items:
                continue
            lines.append("")
            sec_title = _style_catalog(f"{title} ({len(group_items)})", "1", color=color)
            sec_sub = _style_catalog(f"- {subtitle}", "2", color=color)
            lines.append(f"{sec_title} {sec_sub}")
            for item in group_items:
                name = str(item["card_class"])
                if item.get("discoverable") is False:
                    name_label = f"{name} [legacy]"
                else:
                    name_label = name
                n_fields = len(item.get("fields", ()))
                desc = _truncate_line(str(item.get("description") or ""), max_len=70)
                lines.append(f"  {name_label:<{width_name}}  {n_fields:>2} params  {desc}")

        lines.append("")
        lines.append(
            "Tip: Run 'nepkit cards --card <CardName>' to inspect parameter defaults and constraints."
        )
        return "\n".join(lines)

    lines = []
    for idx, item in enumerate(cards):
        if idx > 0:
            lines.append("")
        req = item.get("requires_input")
        if req is None:
            req_tag = "container"
        elif req:
            req_tag = "requires input"
        else:
            req_tag = "no input required"

        meta_tags = [str(item["kind"]), req_tag]
        if item.get("discoverable") is False:
            meta_tags.append("legacy/hidden")
        title = _style_catalog(str(item["card_class"]), "1", color=color)
        badge = _style_catalog(f"[{' | '.join(meta_tags)}]", "36", color=color)
        lines.append(f"{title}  {badge}")

        if item.get("description"):
            lines.append(f"  {_ascii_text(str(item['description']))}")

        fields = list(item.get("fields", ()))
        if fields:
            lines.append("")
            lines.append(_style_catalog(f"  Parameters ({len(fields)}):", "1", color=color))
            rendered_rows: list[tuple[str, str, str, str]] = []
            for field_info in fields:
                f_name = str(field_info["name"])
                f_type = _format_human_type(
                    str(field_info.get("type", "any")),
                    field_info.get("unit"),
                )
                f_default = _format_default_human(field_info)

                notes: list[str] = []
                choices = field_info.get("choices")
                if choices is not None:
                    opts = " | ".join(_ascii_text(str(c)) for c in choices)
                    notes.append(f"options: {opts}")
                bounds_text = _format_bounds_human(field_info.get("bounds"))
                if bounds_text:
                    notes.append(bounds_text)
                rendered_rows.append((f_name, f_type, f_default, "; ".join(notes)))

            w_name = max(len(r[0]) for r in rendered_rows)
            w_type = max(len(r[1]) for r in rendered_rows)
            w_def = max(len(r[2]) for r in rendered_rows)
            for f_name, f_type, f_default, f_notes in rendered_rows:
                row = f"    {f_name:<{w_name}}  {f_type:<{w_type}}  {f_default:<{w_def}}"
                if f_notes:
                    row += f"  {f_notes}"
                lines.append(row.rstrip())
    return "\n".join(lines)
