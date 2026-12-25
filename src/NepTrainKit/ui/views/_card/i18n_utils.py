"""Small helpers for translated card combo boxes."""

from __future__ import annotations

from collections.abc import Iterable

from loguru import logger
from PySide6.QtCore import QCoreApplication


def _combo_label(owner, label: str) -> str:
    """Translate combo labels that are passed through stable data keys."""
    translated = QCoreApplication.translate("CardCombo", label)
    if translated != label:
        return translated
    return owner.tr(label)


def add_translated_items(owner, combo, items: Iterable[str | tuple[str, str]]) -> None:
    """Add translated combo labels while storing stable string keys in userData."""
    for item in items:
        if isinstance(item, tuple):
            value, label = item
        else:
            value = label = item
        combo.addItem(_combo_label(owner, label), userData=value)


def _translation_catalog() -> None:
    """Literal catalog for lupdate; add translated combo labels here."""
    QCoreApplication.translate("CardCombo", "Follow input")
    QCoreApplication.translate("CardCombo", "3D periodic")
    QCoreApplication.translate("CardCombo", "Nonperiodic")
    QCoreApplication.translate("CardCombo", "Auto-select placement")
    QCoreApplication.translate("CardCombo", "Random molecular orientation")
    QCoreApplication.translate("CardCombo", "Water dipole orientation")
    QCoreApplication.translate("CardCombo", "Supported ion hydration")
    QCoreApplication.translate("CardCombo", "Loose random placement")
    QCoreApplication.translate("CardCombo", "Dense water placement")
    QCoreApplication.translate("CardCombo", "Fixed molecule count")
    QCoreApplication.translate("CardCombo", "Nominal density from full cell")
    QCoreApplication.translate("CardCombo", "Compact clearance (0.62×)")
    QCoreApplication.translate("CardCombo", "Standard clearance (0.70×)")
    QCoreApplication.translate("CardCombo", "Conservative clearance (0.78×)")
    QCoreApplication.translate("CardCombo", "Period (L_D)")
    QCoreApplication.translate("CardCombo", "Single-spin tilt")
    QCoreApplication.translate("CardCombo", "Atom pair canting")
    QCoreApplication.translate("CardCombo", "Group pair canting")
    QCoreApplication.translate("CardCombo", "Moment magnitude")
    QCoreApplication.translate("CardCombo", "Manual indices")
    QCoreApplication.translate("CardCombo", "Auto by neighbor shell")
    QCoreApplication.translate("CardCombo", "Global anisotropy")
    QCoreApplication.translate("CardCombo", "Bulk / Bloch")
    QCoreApplication.translate("CardCombo", "Interfacial / Cycloidal")
    QCoreApplication.translate("CardCombo", "General spiral")
    QCoreApplication.translate("CardCombo", "Generate directions")
    QCoreApplication.translate("CardCombo", "Rotate input moments")
    QCoreApplication.translate("CardCombo", "Random")
    QCoreApplication.translate("CardCombo", "Coefficient table")
    QCoreApplication.translate("CardCombo", "Cell reciprocal vector")
    QCoreApplication.translate("CardCombo", "Cartesian vector")
    QCoreApplication.translate("CardCombo", "Isotropic volume")
    QCoreApplication.translate("CardCombo", "Uniaxial strain")
    QCoreApplication.translate("CardCombo", "Biaxial strain")
    QCoreApplication.translate("CardCombo", "Symmetric shear")
    QCoreApplication.translate("CardCombo", "Bain / tetragonal")
    QCoreApplication.translate("CardCombo", "Angle gradient (deg/A)")
    QCoreApplication.translate("CardCombo", "Both")
    QCoreApplication.translate("CardCombo", "Clockwise")
    QCoreApplication.translate("CardCombo", "Counterclockwise")
    QCoreApplication.translate("CardCombo", "Continuous by position")
    QCoreApplication.translate("CardCombo", "Layer-locked")
    QCoreApplication.translate("CardCombo", "Existing initial magmoms")
    QCoreApplication.translate("CardCombo", "Map/default magnitude")
    QCoreApplication.translate("CardCombo", "Existing moments")
    QCoreApplication.translate("CardCombo", "Element map / default")
    QCoreApplication.translate("CardCombo", "Existing magmoms")
    QCoreApplication.translate("CardCombo", "Element map/default")
    QCoreApplication.translate("CardCombo", "Constant magnitude")
    QCoreApplication.translate("CardCombo", "Collinear (scalar)")
    QCoreApplication.translate("CardCombo", "Non-collinear (vector)")
    QCoreApplication.translate("CardCombo", "Collinear along reference axis")
    QCoreApplication.translate("CardCombo", "Non-collinear 3D vectors")
    QCoreApplication.translate("CardCombo", "uniaxial")
    QCoreApplication.translate("CardCombo", "biaxial")
    QCoreApplication.translate("CardCombo", "triaxial")
    QCoreApplication.translate("CardCombo", "isotropic")
    QCoreApplication.translate("CardCombo", "k-vector")
    QCoreApplication.translate("CardCombo", "group A/B")
    QCoreApplication.translate("CardCombo", "Coordinate-layer k-vector")
    QCoreApplication.translate("CardCombo", "Existing group labels")
    QCoreApplication.translate("CardCombo", "sphere")
    QCoreApplication.translate("CardCombo", "cone")
    QCoreApplication.translate("CardCombo", "plane")
    QCoreApplication.translate("CardCombo", "axis")
    QCoreApplication.translate("CardCombo", "Full sphere")
    QCoreApplication.translate("CardCombo", "Cone around reference axis")
    QCoreApplication.translate("CardCombo", "Plane perpendicular to reference axis")
    QCoreApplication.translate("CardCombo", "Along +/- reference axis")
    QCoreApplication.translate("CardCombo", "Flip fraction")
    QCoreApplication.translate("CardCombo", "Randomize fraction")
    QCoreApplication.translate("CardCombo", "Cone disorder")
    QCoreApplication.translate("CardCombo", "Flip selected moments")
    QCoreApplication.translate("CardCombo", "Assign random directions")
    QCoreApplication.translate("CardCombo", "Deflect within a cone")
    QCoreApplication.translate("CardCombo", "Perturb around current directions")
    QCoreApplication.translate("CardCombo", "Replace with random directions")
    QCoreApplication.translate("CardCombo", "Exponential (longer tail)")
    QCoreApplication.translate("CardCombo", "Squared exponential (smoother nearby)")
    QCoreApplication.translate("CardCombo", "Rotate in the layer plane")
    QCoreApplication.translate("CardCombo", "Custom spin plane")
    QCoreApplication.translate("CardCombo", "x")
    QCoreApplication.translate("CardCombo", "y")
    QCoreApplication.translate("CardCombo", "z")
    QCoreApplication.translate("CardCombo", "Lattice a")
    QCoreApplication.translate("CardCombo", "Lattice b")
    QCoreApplication.translate("CardCombo", "Lattice c")
    QCoreApplication.translate("CardCombo", "constant volume")
    QCoreApplication.translate("CardCombo", "scale volume")
    QCoreApplication.translate("CardCombo", "free c")
    QCoreApplication.translate("CardCombo", "fixed")
    QCoreApplication.translate("CardCombo", "density")
    QCoreApplication.translate("CardCombo", "auto")
    QCoreApplication.translate("CardCombo", "general")
    QCoreApplication.translate("CardCombo", "water")
    QCoreApplication.translate("CardCombo", "ion-water")
    QCoreApplication.translate("CardCombo", "loose")
    QCoreApplication.translate("CardCombo", "dense")
    QCoreApplication.translate("CardCombo", "Grid")
    QCoreApplication.translate("CardCombo", "Sobol")
    QCoreApplication.translate("CardCombo", "Equal+Reflow")
    QCoreApplication.translate("CardCombo", "Capacity-weighted")
    QCoreApplication.translate("CardCombo", "Equal (legacy)")
    QCoreApplication.translate("CardCombo", "Binary (2)")
    QCoreApplication.translate("CardCombo", "Ternary (3)")
    QCoreApplication.translate("CardCombo", "Quaternary (4)")
    QCoreApplication.translate("CardCombo", "Quinary (5)")
    QCoreApplication.translate("CardCombo", "Binary + ternary (2,3)")
    QCoreApplication.translate("CardCombo", "Binary to quaternary (2-4)")
    QCoreApplication.translate("CardCombo", "Quaternary + quinary (4,5)")
    QCoreApplication.translate("CardCombo", "All feasible (2-5)")
    QCoreApplication.translate("CardCombo", "All feasible, high-order first (5-2)")
    QCoreApplication.translate("CardCombo", "Repeat factors")
    QCoreApplication.translate("CardCombo", "Target lengths")
    QCoreApplication.translate("CardCombo", "Atom budget")
    QCoreApplication.translate("CardCombo", "Balance component counts")
    QCoreApplication.translate("CardCombo", "Favor larger composition spaces")
    QCoreApplication.translate("CardCombo", "Legacy equal split")
    QCoreApplication.translate("CardCombo", "fcc")
    QCoreApplication.translate("CardCombo", "bcc")
    QCoreApplication.translate("CardCombo", "hcp")
    QCoreApplication.translate("CardCombo", "fcc111")
    QCoreApplication.translate("CardCombo", "FCC conventional cell")
    QCoreApplication.translate("CardCombo", "BCC conventional cell")
    QCoreApplication.translate("CardCombo", "HCP primitive cell")
    QCoreApplication.translate("CardCombo", "FCC (111)-oriented periodic cell")
    QCoreApplication.translate("CardCombo", "A1/fcc")
    QCoreApplication.translate("CardCombo", "A2/bcc")
    QCoreApplication.translate("CardCombo", "A3/hcp")
    QCoreApplication.translate("CardCombo", "L12/A3B")
    QCoreApplication.translate("CardCombo", "B2/AB")
    QCoreApplication.translate("CardCombo", "L10/AB")
    QCoreApplication.translate("CardCombo", "A1 / FCC (single sublattice)")
    QCoreApplication.translate("CardCombo", "A2 / BCC (single sublattice)")
    QCoreApplication.translate("CardCombo", "A3 / HCP (single sublattice)")
    QCoreApplication.translate("CardCombo", "L1₂ / A₃B")
    QCoreApplication.translate("CardCombo", "B2 / AB")
    QCoreApplication.translate("CardCombo", "L1₀ / AB")
    QCoreApplication.translate("CardCombo", "Auto (Comp tag)")
    QCoreApplication.translate("CardCombo", "Auto detect")
    QCoreApplication.translate("CardCombo", "Fractional a")
    QCoreApplication.translate("CardCombo", "Fractional b")
    QCoreApplication.translate("CardCombo", "Fractional c")
    QCoreApplication.translate("CardCombo", "Auto locate")
    QCoreApplication.translate("CardCombo", "Manual position")
    QCoreApplication.translate("CardCombo", "Fixed")
    QCoreApplication.translate("CardCombo", "Gradient")
    QCoreApplication.translate("CardCombo", "Manual")
    QCoreApplication.translate("CardCombo", "Exact")
    QCoreApplication.translate("CardCombo", "Random")
    QCoreApplication.translate("CardCombo", "Fraction of slip vector")
    QCoreApplication.translate("CardCombo", "Actual distance (Å)")
    QCoreApplication.translate("CardCombo", "Middle interlayer gap")
    QCoreApplication.translate("CardCombo", "Fraction of projected thickness")
    QCoreApplication.translate("CardCombo", "After a layer index")
    QCoreApplication.translate("CardCombo", "all")
    QCoreApplication.translate("CardCombo", "elements")
    QCoreApplication.translate("CardCombo", "indices")
    QCoreApplication.translate("CardCombo", "z_range")
    QCoreApplication.translate("CardCombo", "Auto (follow input PBC)")
    QCoreApplication.translate("CardCombo", "Force full 3D PBC")
    QCoreApplication.translate("CardCombo", "Nonperiodic molecule")
    QCoreApplication.translate("CardCombo", "Auto-detect solvent / ion")
    QCoreApplication.translate("CardCombo", "General random orientation")
    QCoreApplication.translate("CardCombo", "Water dipole orientation")
    QCoreApplication.translate("CardCombo", "Ion-water first shell")
    QCoreApplication.translate("CardCombo", "Loose collision profile")
    QCoreApplication.translate("CardCombo", "Dense collision profile")
    QCoreApplication.translate("CardCombo", "All host atoms")
    QCoreApplication.translate("CardCombo", "By element")
    QCoreApplication.translate("CardCombo", "By 1-based atom index")
    QCoreApplication.translate("CardCombo", "By Cartesian z range")
    QCoreApplication.translate("CardCombo", "Fixed molecule count")
    QCoreApplication.translate("CardCombo", "Nominal solvent density")
    QCoreApplication.translate("CardCombo", "Auto-detect solvent type")
    QCoreApplication.translate("CardCombo", "General collision profile")
    QCoreApplication.translate("CardCombo", "Water collision profile")
    QCoreApplication.translate("CardCombo", "Custom")
    QCoreApplication.translate("CardCombo", "Flat stack (no warp)")
    QCoreApplication.translate("CardCombo", "Flat stack")
    QCoreApplication.translate("CardCombo", "Step at x=0")
    QCoreApplication.translate("CardCombo", "Surface gap")
    QCoreApplication.translate("CardCombo", "Copy translation (legacy)")
    QCoreApplication.translate("CardCombo", "Input composition")
    QCoreApplication.translate("CardCombo", "Manual counts")
    QCoreApplication.translate("CardCombo", "2D sine ripple")
    QCoreApplication.translate("CardCombo", "Gaussian bump")
    QCoreApplication.translate("CardCombo", "Paraboloid")
    QCoreApplication.translate("CardCombo", "Stripe ripple")
    QCoreApplication.translate("CardCombo", "Step (x>0)")
    QCoreApplication.translate("CardCombo", "All atoms")
    QCoreApplication.translate("CardCombo", "Selected elements")
    QCoreApplication.translate("CardCombo", "Cartesian z range")
    QCoreApplication.translate("CardCombo", "Global canting")
    QCoreApplication.translate("CardCombo", "Single-spin tilt")
    QCoreApplication.translate("CardCombo", "Atom-pair canting")
    QCoreApplication.translate("CardCombo", "Group-pair canting")
    QCoreApplication.translate("CardCombo", "First eligible atom")
    QCoreApplication.translate("CardCombo", "All eligible atoms")
    QCoreApplication.translate("CardCombo", "Explicit indices")
    QCoreApplication.translate("CardCombo", "Manual indices")
    QCoreApplication.translate("CardCombo", "Auto by neighbor shell")
    QCoreApplication.translate("CardCombo", "Any")
    QCoreApplication.translate("CardCombo", "Near axis")
    QCoreApplication.translate("CardCombo", "Near plane")
    QCoreApplication.translate("CardCombo", "Any direction")
    QCoreApplication.translate("CardCombo", "Near an axis")
    QCoreApplication.translate("CardCombo", "Near a plane")
    QCoreApplication.translate("CardCombo", "In plane (normal)")
    QCoreApplication.translate("CardCombo", "Positive only")
    QCoreApplication.translate("CardCombo", "Negative only")
    QCoreApplication.translate("CardCombo", "Both (+/- pair)")
    QCoreApplication.translate("CardCombo", "Auto from layer count")
    QCoreApplication.translate("CardCombo", "Clockwise then counterclockwise")
    QCoreApplication.translate("CardCombo", "Counterclockwise then clockwise")
    QCoreApplication.translate("CardCombo", "Cone around reference")
    QCoreApplication.translate("CardCombo", "Full random directions")
    QCoreApplication.translate("CardCombo", "exponential")
    QCoreApplication.translate("CardCombo", "squared exponential")
    QCoreApplication.translate("CardCombo", "(100) planes")
    QCoreApplication.translate("CardCombo", "(010) planes")
    QCoreApplication.translate("CardCombo", "(001) planes")
    QCoreApplication.translate("CardCombo", "(110) planes")
    QCoreApplication.translate("CardCombo", "(111) planes")


def combo_value(combo, fallback: str = "") -> str:
    """Return the stable item key, falling back to visible text for legacy widgets."""
    value = combo.currentData()
    if value is None:
        return combo.currentText() or fallback
    return str(value)


def set_combo_value(combo, value: object) -> None:
    """Select a combo item by stable key, falling back to visible text."""
    text = str(value)
    index = combo.findData(text)
    if index >= 0:
        combo.setCurrentIndex(index)
        return

    text_index = combo.findText(text)
    if text_index >= 0:
        combo.setCurrentIndex(text_index)
        return

    normalized = text.strip().casefold()
    if normalized:
        data_matches = [
            idx
            for idx in range(combo.count())
            if (item_data := combo.itemData(idx)) is not None
            and str(item_data).strip().casefold() == normalized
        ]
        if len(data_matches) == 1:
            combo.setCurrentIndex(data_matches[0])
            return

        text_matches = [
            idx
            for idx in range(combo.count())
            if str(combo.itemText(idx)).strip().casefold() == normalized
        ]
        if len(text_matches) == 1:
            combo.setCurrentIndex(text_matches[0])
            return

    combo_name = combo.objectName() or type(combo).__name__
    available = [
        combo.itemData(idx) if combo.itemData(idx) is not None else combo.itemText(idx)
        for idx in range(combo.count())
    ]
    logger.warning(
        "set_combo_value: value {!r} did not match any item in {} (available={})",
        value,
        combo_name,
        available,
    )
    combo.setCurrentText(text)
