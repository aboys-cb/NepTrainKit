"""Unlabelled, reproducible response experiments. No reference accuracy is inferred."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json

import numpy as np
from ase.io import read, write

from NepTrainKit.core.magnetism import existing_moment_vectors, set_initial_magmoms_safe
from NepTrainKit.core.magnetic_response import MagneticResponseScanOperation, LocalMagneticResponseParams
from .base import Evaluation, Issue, Metric, ValidationProtocol

CONFIG_KEY = "ntk_diagnostic"
KINDS = {
    "volume": ("Volume response", "ΔV/V (%)"),
    "displacement": ("Local displacement", "Displacement (Å)"),
    "spin_angle": ("Local spin rotation", "Angle (°)"),
    "spin_magnitude": ("Local spin magnitude", "Moment scale factor"),
}


class UnsupportedDiagnostic(ValueError):
    pass


@dataclass(frozen=True)
class DiagnosticSpec:
    kind: str = "volume"
    low: float = -8.0
    high: float = 8.0
    points: int = 17
    atom: int = 0  # zero-based internally; the editor uses one-based indices
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    derivative_step: float = 0.1  # in the plotted coordinate's unit
    abs_tolerance: float = 0.000001  # total-energy derivative, eV / coordinate unit
    rel_tolerance: float = 0.02
    zero_field: bool = False
    no_soc: bool = False
    variable_moments: bool = False

    @property
    def origin(self):
        return 1.0 if self.kind == "spin_magnitude" else 0.0

    def coordinates(self):
        return np.unique(np.append(np.linspace(self.low, self.high, self.points), self.origin))

    def validate(self, seed):
        if self.kind not in KINDS:
            raise ValueError("Choose a supported diagnostic type.")
        numbers = [self.low, self.high, self.derivative_step, self.abs_tolerance, self.rel_tolerance, *self.axis]
        if not np.isfinite(numbers).all() or len(self.axis) != 3 or np.linalg.norm(self.axis) < 1e-10:
            raise ValueError("Parameters and direction must be finite numbers, and the direction cannot be zero.")
        if not self.low < self.high or not self.low <= self.origin <= self.high:
            raise ValueError("The scan range must include the initial state, with the lower bound smaller than the upper bound.")
        if not isinstance(self.points, int) or not 3 <= self.points <= 101:
            raise ValueError("The number of sample points must be between 3 and 101.")
        if self.derivative_step <= 0 or self.abs_tolerance <= 0 or not 0 <= self.rel_tolerance <= 1:
            raise ValueError("The derivative step and absolute tolerance must be positive, and the relative tolerance must be within [0, 1].")
        if not len(seed) or not np.isfinite(seed.positions).all() or not np.isfinite(seed.cell).all():
            raise ValueError("The input structure is empty or contains non-finite coordinates.")
        if np.any(seed.pbc) and abs(np.linalg.det(seed.cell)) < 1e-10:
            raise ValueError("Periodic structures require a nonsingular cell.")
        if not isinstance(self.atom, int) or not 0 <= self.atom < len(seed):
            raise ValueError("The target atom index is out of range.")
        if self.kind == "volume" and (abs(np.linalg.det(seed.cell)) < 1e-10 or min(self.low, -self.derivative_step) <= -100):
            raise ValueError("Volume scans require a valid cell and a positive volume scale factor.")
        if self.kind.startswith("spin"):
            moments = existing_moment_vectors(seed, lift_scalar=False)
            if moments is None or not np.isfinite(moments).all() or np.linalg.norm(moments[self.atom]) < 1e-10:
                raise ValueError("Magnetic diagnostics require explicit 3D magnetic moments, and the target atom moment cannot be zero.")
            if self.kind == "spin_angle" and np.linalg.norm(np.cross(moments[self.atom], self.axis)) < 1e-10:
                raise ValueError("The rotation axis is parallel to the target magnetic moment; choose another rotation axis.")
        if self.kind == "spin_magnitude" and (self.low < 0 or self.derivative_step >= 1):
            raise ValueError("Moment magnitude scaling must be non-negative, and the derivative step must be less than 1.")


def read_seed_structures(path):
    """Read initial geometries, including identity-only CIF exports from ABACUS."""
    from ase.spacegroup.spacegroup import SpacegroupValueError

    try:
        return read(path, index=":")
    except SpacegroupValueError:
        if not str(path).lower().endswith(".cif"):
            raise

    from ase.io.cif import CIFBlock, parse_cif

    images = []
    for block in parse_cif(str(path)):
        if not block.has_structure():
            continue
        try:
            atoms = block.get_atoms()
        except SpacegroupValueError:
            identifiers = (
                "_space_group.it_number", "_space_group_it_number", "_symmetry_int_tables_number",
                "_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m",
                "_space_group.patterson_name_h-m",
            )
            operations = next((block[key] for key in (
                "_space_group_symop_operation_xyz", "_space_group_symop.operation_xyz",
                "_symmetry_equiv_pos_as_xyz",
            ) if key in block), [])
            if isinstance(operations, str):
                operations = [operations]
            identity_only = operations and all("".join(op.lower().split()) == "x,y,z" for op in operations)
            if any(block.get(key) is not None for key in identifiers) or not identity_only:
                raise ValueError("CIF space-group information is incomplete or invalid and cannot be completed safely; provide a space-group number or name.") from None
            # Only the identity is explicitly supplied. Do not guess a group for
            # other operations, drop symmetry, or modify the user's source file.
            tags = dict(block)
            tags["_space_group_it_number"] = 1
            atoms = CIFBlock(block.name, tags).get_atoms()
        images.append(atoms)
    return images


def as_ase_atoms(frame):
    """Return ``frame`` as an ASE ``Atoms`` object.

    Seeds reach the diagnostics from two directions: files, which ``ase.io.read``
    already returns as ``Atoms``, and the viewer, which hands over NepTrainKit's
    own :class:`~NepTrainKit.core.structure.Structure`. That class is a plain
    container with no ``calc``, ``arrays`` or ``set_constraint``, so everything
    below in this module must work on atoms and not on whichever object happened
    to arrive.

    Parameters
    ----------
    frame : ase.Atoms or NepTrainKit.core.structure.Structure
        Frame to normalize.

    Returns
    -------
    ase.Atoms
        The same geometry as ASE atoms, so callers can rely on the ASE API.
    """
    if hasattr(frame, "set_constraint") and hasattr(frame, "arrays"):
        return frame
    # Imported here so this module stays usable without the structure package.
    from ase import Atoms

    positions = np.asarray(frame.atomic_properties["pos"], dtype=float)
    numbers = np.asarray(frame.atomic_properties["numbers"]).astype(int)
    pbc = frame.additional_fields.get("pbc", True)
    return Atoms(
        positions=positions,
        numbers=numbers,
        cell=np.asarray(frame.lattice, dtype=float).reshape(3, 3),
        pbc=bool(np.all(pbc)),
    )


def clean_seed(atoms):
    """Keep geometry and explicitly supplied moments; never turn predictions into labels."""
    atoms = as_ase_atoms(atoms)
    seed = atoms.copy()
    seed.calc = None
    seed.set_constraint()
    moments = existing_moment_vectors(atoms, lift_scalar=False)
    for key in list(seed.arrays):
        if key not in ("positions", "numbers"):
            del seed.arrays[key]
    seed.info.clear()
    if moments is not None:
        set_initial_magmoms_safe(seed, moments)
    return seed


def encode_experiment(seed, spec):
    spec.validate(seed)
    seed = clean_seed(seed)
    seed.info[CONFIG_KEY] = asdict(spec)
    stream = io.StringIO()
    write(stream, [seed], format="extxyz")
    return stream.getvalue().encode()


def experiment(frames):
    if len(frames) != 1:
        raise ValueError("Each diagnostic experiment must have exactly one fixed initial structure.")
    raw = frames[0].info.get(CONFIG_KEY)
    if isinstance(raw, str):
        raw = json.loads(raw)
    spec = DiagnosticSpec(**raw) if isinstance(raw, dict) else None
    if spec is None:
        raise ValueError("Diagnostic parameters are missing. Create the experiment via New reference-free diagnostic.")
    spec.validate(frames[0])
    return clean_seed(frames[0]), spec


def scan_frames(seed, spec, coordinates):
    """Reuse card magnetic transformations; return exactly the requested coordinates."""
    axis = np.asarray(spec.axis, dtype=float)
    axis /= np.linalg.norm(axis)
    if spec.kind.startswith("spin"):
        # The shared card operation requires a complete group containing its origin.
        coords = np.unique(np.r_[coordinates, spec.origin])
        if len(coords) < 3:
            coords = np.unique(np.r_[coords, spec.origin - spec.derivative_step, spec.origin + spec.derivative_step])
        kwargs = dict(target_mode="Explicit indices", target_indices=str(spec.atom + 1),
                      rotation_axis=tuple(axis), max_outputs=110)
        if spec.kind == "spin_angle":
            params = LocalMagneticResponseParams(response_kind="Single-spin tilt", coordinate_scan_deg=",".join(map(str, coords)), **kwargs)
        else:
            params = LocalMagneticResponseParams(response_kind="Moment magnitude", moment_scale_scan=",".join(map(str, coords)), **kwargs)
        generated = MagneticResponseScanOperation().generate_local(seed, params)
        unit = 180 / np.pi if spec.kind == "spin_angle" else 1
        actual = [float(frame.info["response_coordinate"]) * unit + spec.origin for frame in generated]
        return [clean_seed(generated[int(np.argmin(np.abs(np.asarray(actual) - x)))]) for x in coordinates]
    frames = []
    for x in coordinates:
        frame = clean_seed(seed)
        if spec.kind == "volume":
            frame.set_cell(seed.cell * np.cbrt(1 + x / 100), scale_atoms=True)
        else:
            frame.positions[spec.atom] += x * axis
        frames.append(frame)
    return frames


def _energies(prediction, count):
    values = np.asarray(prediction.energy, dtype=float).reshape(-1)
    if len(values) != count or not np.isfinite(values).all():
        raise ValueError("The model returned an unexpected number of energies or non-finite values.")
    return values


def scan_numeric_derivative(x, energy):
    """Differentiate the saved total energies on their actual, possibly nonuniform grid."""
    x, energy = np.asarray(x, dtype=float), np.asarray(energy, dtype=float)
    if len(x) < 3 or x.shape != energy.shape or not np.isfinite(x).all() or not np.isfinite(energy).all() or np.any(np.diff(x) <= 0):
        return None
    return np.gradient(energy, x, edge_order=2).tolist()


def _derivatives(prediction, frames, spec):
    n = len(frames[0])
    axis = np.asarray(spec.axis, dtype=float) / np.linalg.norm(spec.axis)
    if spec.kind == "volume":
        raw = getattr(prediction, "structure_virials", None)
        if raw is None:
            return None
        virial = np.asarray(raw).reshape(len(frames), 3, 3)
        # Adapter structure_virials are mean per atom, while finite differences use total E.
        return -n * np.trace(virial, axis1=1, axis2=2) / (300 * (1 + spec.coordinates() / 100))
    if spec.kind == "displacement":
        raw = getattr(prediction, "forces", None)
        return None if raw is None else -np.asarray(raw).reshape(len(frames), n, 3)[:, spec.atom] @ axis
    raw = getattr(prediction, "mforces", None)
    if raw is None:
        return None
    mforce = np.asarray(raw).reshape(len(frames), n, 3)[:, spec.atom]
    moments = np.asarray([existing_moment_vectors(frame, lift_scalar=False)[spec.atom] for frame in frames])
    if spec.kind == "spin_angle":
        tangent = np.cross(axis, moments) * np.pi / 180
    else:
        origin_index = int(np.argmin(abs(spec.coordinates() - 1)))
        tangent = np.broadcast_to(moments[origin_index], moments.shape)
    return -np.einsum("ij,ij->i", mforce, tangent)


class DiagnosticProtocol(ValidationProtocol):
    kind = "diagnostic"
    title = "Reference-free diagnostic"
    supports_spin = True
    metrics = (Metric("energy_span", "Response energy span", "meV/atom", better="none", headline=True),
               Metric("check_failures", "Consistency check failures", "", better="none", headline=True))

    def check(self, frames):
        try:
            experiment(frames)
            return []
        except (ValueError, TypeError, KeyError) as exc:
            return [Issue("error", str(exc))]

    def summarize_reference(self, frames):
        seed, spec = experiment(frames)
        return {"formula": seed.get_chemical_formula(), "atoms": len(seed), "kind": spec.kind,
                "title": KINDS[spec.kind][0], "x_label": KINDS[spec.kind][1],
                "coordinates": spec.coordinates().tolist(), "spec": asdict(spec), "reference": None}

    def evaluate(self, predictor, frames):
        seed, spec = experiment(frames)
        if spec.kind.startswith("spin") and not getattr(predictor, "is_spin_model", False):
            raise UnsupportedDiagnostic("This model does not support magnetic inputs and cannot run spin-response diagnostics.")
        if getattr(predictor, "is_spin_model", False) and existing_moment_vectors(seed, lift_scalar=False) is None:
            raise UnsupportedDiagnostic("Magnetic models require explicit 3D magnetic moments; default moments are never filled in automatically.")
        if spec.kind == "spin_magnitude" and not spec.variable_moments:
            raise UnsupportedDiagnostic("Variable magnetic moment magnitude support has not been declared for this model; the magnitude experiment was skipped.")
        xs = spec.coordinates()
        structures = scan_frames(seed, spec, xs)
        prediction = predictor.predict(structures)
        energies = _energies(prediction, len(xs))
        derivatives = _derivatives(prediction, structures, spec)
        if derivatives is not None and not np.isfinite(derivatives).all():
            raise ValueError("The model returned non-finite forces, virials, or magnetic forces.")
        checks = []
        origin = int(np.argmin(abs(xs - spec.origin)))
        h = spec.derivative_step
        probes = [spec.origin + s * h / divisor for divisor in (1, 2, 4) for s in (-1, 1)]
        probe_e = _energies(predictor.predict(scan_frames(seed, spec, probes)), 6)
        numeric = [(probe_e[2*i+1] - probe_e[2*i]) / (2*h/divisor) for i, divisor in enumerate((1, 2, 4))]
        if not np.isfinite(numeric).all():
            raise ValueError("The finite-difference derivative is not finite; adjust the step size or narrow the scan range.")
        drift = abs(numeric[-1] - numeric[-2])
        tolerance = spec.abs_tolerance + spec.rel_tolerance * abs(numeric[-1])
        analytic = None if derivatives is None else float(derivatives[origin])
        if analytic is None:
            status, reason = "not_applicable", "The backend did not provide forces, virials, or magnetic forces for this coordinate."
        elif drift > tolerance:
            status, reason = "undetermined", "The derivative did not converge after halving the step size; adjust the step size and rerun."
        else:
            tolerance = spec.abs_tolerance + spec.rel_tolerance * max(abs(numeric[-1]), abs(analytic))
            status = "pass" if abs(numeric[-1] - analytic) <= tolerance + drift else "fail"
            reason = "Compares the central finite difference of total energy at the initial state against the model analytic derivative; external accuracy is not evaluated."
        checks.append(dict(name="Energy–generalized force consistency", status=status, reason=reason, analytic=analytic,
                           numeric=numeric, steps=[h, h/2, h/4], drift=drift, tolerance=tolerance,
                           unit="eV / " + KINDS[spec.kind][1]))
        # Translational invariance is valid for these position-independent NEP models.
        shifted = clean_seed(seed)
        shifted.positions += np.array([0.173, -0.219, 0.137])
        e_shift = _energies(predictor.predict([shifted]), 1)[0]
        delta = float(abs(e_shift - energies[origin]) / len(seed))
        checks.append(dict(name="Global translational invariance", status="pass" if delta <= 1e-5 else "fail",
                           reason="Fixed cell and moments; translate all atoms; tolerance 1e-5 eV/atom.", residual=delta, unit="eV/atom"))
        if spec.kind.startswith("spin"):
            moments = existing_moment_vectors(seed, lift_scalar=False)
            for title, enabled, disabled_reason, enabled_reason, transform in (
                (
                    "Time-reversal symmetry",
                    spec.zero_field,
                    "Applicability condition not declared. Checked only under the assumption of zero external field and no explicit time-reversal-breaking terms.",
                    "Checked only under the assumption of zero external field and no explicit time-reversal-breaking terms. Tolerance 1e-5 eV/atom.",
                    -moments,
                ),
                (
                    "Global spin-rotation invariance",
                    spec.zero_field and spec.no_soc,
                    "Applicability condition not declared. Checked only under the assumption of no SOC, zero external field, and no spin-anisotropy terms.",
                    "Checked only under the assumption of no SOC, zero external field, and no spin-anisotropy terms. Tolerance 1e-5 eV/atom.",
                    moments @ np.array([[0,1,0],[0,0,1],[1,0,0]]),
                ),
            ):
                if not enabled:
                    checks.append(dict(name=title, status="not_applicable", reason=disabled_reason))
                    continue
                transformed = clean_seed(seed)
                set_initial_magmoms_safe(transformed, transform)
                e = _energies(predictor.predict([transformed]), 1)[0]
                delta = float(abs(e - energies[origin]) / len(seed))
                checks.append(dict(name=title, status="pass" if delta <= 1e-5 else "fail",
                                   reason=enabled_reason, residual=delta, unit="eV/atom"))
        response = (energies - energies[origin]) * 1000 / len(seed)
        return Evaluation(
            {"energy_span": float(np.ptp(response)), "check_failures": sum(c["status"] == "fail" for c in checks)},
            {"kind": spec.kind, "x": xs.tolist(), "energy": energies.tolist(), "relative_energy": response.tolist(),
             "derivative": None if derivatives is None else derivatives.tolist(), "checks": checks,
             "scan_numeric_derivative": scan_numeric_derivative(xs, energies),
             "spec": asdict(spec), "reference": None, "origin_index": origin,
             "note": "Model response and internal consistency checks only; external accuracy is not verified. Negative curvature may indicate an unstable initial state and is not automatically treated as an error."},
        )
