#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Registry for mapping result artifacts to loader implementations."""
from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from NepTrainKit.core.io import ResultData, NepTrainResultData, NepDipoleResultData, NepPolarizabilityResultData
from NepTrainKit.core.utils import get_nep_type
from NepTrainKit.paths import PathLike, as_path




class ResultLoader(Protocol):
    """Loader interface used to discover and materialise result data."""

    name: str

    def matches(self, path: PathLike) -> bool:  # pragma: no cover - protocol
        """Return ``True`` when this loader can handle ``path``."""
        ...

    def load(self, path: PathLike):  # pragma: no cover - protocol
        """Materialise a result object from ``path``."""
        ...


DumpImportPromptHandler = Callable[[Any, Any], Any]

_RESULT_LOADERS: list[ResultLoader] = []
_DUMP_IMPORT_PROMPT_HANDLER: DumpImportPromptHandler | None = None


def set_dump_import_prompt_handler(
    handler: DumpImportPromptHandler | None,
) -> None:
    """Register or clear the interactive prompt handler for LAMMPS dump imports."""
    global _DUMP_IMPORT_PROMPT_HANDLER
    _DUMP_IMPORT_PROMPT_HANDLER = handler


def get_dump_import_prompt_handler() -> DumpImportPromptHandler | None:
    """Return the registered interactive prompt handler for LAMMPS dump imports."""
    return _DUMP_IMPORT_PROMPT_HANDLER


def register_result_loader(loader: ResultLoader) -> ResultLoader:
    """Register a loader so that it participates in result discovery.

    Parameters
    ----------
    loader : ResultLoader
        An instance of a concrete `ResultLoader` subclass.

    Returns
    -------
    ResultLoader
        The same `loader` instance, allowing use as a decorator.

    Examples
    --------
    >>> from NepTrainKit.core.io.registry import DeepmdFolderLoader, NepModelTypeLoader
    >>> register_result_loader(DeepmdFolderLoader())
    >>> register_result_loader(
    ...     NepModelTypeLoader("nep_train", {0, 3},
    ...                        'NepTrainKit.core.io:NepTrainResultData')
    ... )
    >>> register_result_loader(
    ...     NepModelTypeLoader("nep_dipole", {1},
    ...                        'NepTrainKit.core.io:NepDipoleResultData')
    ... )
    >>> register_result_loader(
    ...     NepModelTypeLoader("nep_polar", {2},
    ...                        'NepTrainKit.core.io:NepPolarizabilityResultData')
    ... )
    >>> register_result_loader(OtherLoader())
    """

    _RESULT_LOADERS.append(loader)
    return loader


def matches_result_loader(path: PathLike) -> bool:
    """
       Return ``True`` if any registered loader recognises ``path``.

       Parameters
       ----------
       path : str or os.PathLike
           File or directory to be examined.

       Returns
       -------
       bool
           ``True`` if *path* is recognised by at least one loader.

       Examples
       --------
       >>> matches_result_loader("./train.xyz")
       True
       """

    candidate = as_path(path)
    for loader in _RESULT_LOADERS:
        try:
            if loader.matches(candidate):
                return True
        except Exception:  # pragma: no cover - defensive
            continue
    return False


def load_result_data(
    path: PathLike,
    *,
    nep_model_options: Callable[[Path], dict[str, Path | bool]] | None = None,
) -> ResultData | None:
    """
        Load result data for *path* via the first matching loader.

        Parameters
        ----------
        path : PathLike
            File or directory to be loaded.
        nep_model_options : callable, optional
            Configure ordinary NEP input after specialized loaders have had a
            chance to recognize the dataset.

        Returns
        -------
        ResultData or None
            The loaded dataset if any loader recognises *path*, else ``None``.

        Examples
        --------
        >>> dataset = load_result_data("./train.xyz")
        >>> dataset.load()
        >>> print(dataset)
        """

    candidate = as_path(path)
    last_error: Exception | None = None
    for loader in _RESULT_LOADERS:
        try:
            matched = loader.matches(candidate)
        except Exception as error:  # pragma: no cover - defensive
            logger.debug(
                f"{getattr(loader, 'name', type(loader).__name__)} failed to "
                f"inspect {candidate}: {error}"
            )
            continue
        if not matched:
            continue
        if nep_model_options is not None and (
            isinstance(loader, OtherLoader)
            or isinstance(loader, NepModelTypeLoader) and loader._factory is NepTrainResultData
        ):
            return loader.load(candidate, **nep_model_options(candidate))
        try:
            return loader.load(candidate)
        except Exception as error:  # pragma: no cover - defensive
            last_error = error
            logger.debug(
                f"{getattr(loader, 'name', type(loader).__name__)} failed to load "
                f"{candidate}: {error}"
            )
            continue
    if last_error is not None:
        raise last_error
    return None


class DeepmdFolderLoader(ResultLoader):
    """Loader for DeepMD training folders."""

    name = "deepmd_folder"

    def matches(self, path: PathLike) -> bool:
        """Return ``True`` if ``path`` contains a DeepMD training directory."""
        candidate = as_path(path)
        if not candidate.is_dir():
            return False
        try:
            mod = importlib.import_module('.deepmd', __package__)
            return mod.is_deepmd_path(str(candidate))
        except Exception:
            return False

    def load(self, path: PathLike):
        """Instantiate :class:`DeepmdResultData` for ``path``."""
        mod = importlib.import_module('.deepmd', __package__)
        return mod.DeepmdResultData.from_path(str(as_path(path)))

class TaceXYZLoader(ResultLoader):
    """Loader for TACE-prediction EXTXYZ files (fields prefixed with ``TACE_``)."""

    name = "tace_xyz"

    _keys = ("TACE_energy", "TACE_forces", "TACE_virials")

    def matches(self, path: PathLike) -> bool:
        candidate = as_path(path)
        if candidate.is_dir():
            return False
        if candidate.suffix.lower() not in {".xyz", ".extxyz"}:
            return False
        try:
            with candidate.open("r", encoding="utf8", errors="ignore") as f:
                # Skip possible leading blank lines
                first = ""
                while True:
                    first = f.readline()
                    if not first:
                        return False
                    if first.strip():
                        break
                comment = f.readline()
                if not comment:
                    return False
            return any(k in comment for k in self._keys)
        except Exception:
            return False

    def load(self, path: PathLike):
        from .tace import TaceResultData
        return TaceResultData.from_path(str(as_path(path)))


class NepModelTypeLoader(ResultLoader):
    """Stateless loader that selects NEP result data based on associated model type."""

    def __init__(self, name: str, model_types: set[int], factory: NepTrainResultData|NepDipoleResultData|NepPolarizabilityResultData):
        """Bind a NEP model-type loader to ``model_types`` and ``factory``."""
        self.name = name
        self._types = frozenset(model_types)
        self._factory = factory

    @staticmethod
    def _detect_model_type(candidate: Path) -> int:
        """Inspect ``nep.txt`` next to ``candidate`` without mutating shared loader state."""
        return get_nep_type(candidate.parent / 'nep.txt')

    def matches(self, path: PathLike) -> bool:
        """Return ``True`` when ``path`` is an XYZ file associated with target NEP types."""
        candidate = as_path(path)
        if candidate.is_dir() or candidate.suffix.lower() != '.xyz':
            return False
        model_type = self._detect_model_type(candidate)
        return model_type in self._types

    def load(self, path: PathLike, **nep_options):
        """Materialise the configured NEP result loader for ``path``."""
        candidate = as_path(path)
        if self._factory is NepTrainResultData:
            model_type = self._detect_model_type(candidate)
            return self._factory.from_path(str(candidate), model_type=model_type, **nep_options)
        return self._factory.from_path(str(candidate))


class OtherLoader(ResultLoader):
    """Fallback loader that delegates to registered importers."""

    name = "other"

    def matches(self, path: PathLike) -> bool:
        """Return ``True`` when a registered importer can parse ``path``."""
        candidate = as_path(path)
        try:
            imp_mod = importlib.import_module('.importers', __package__)
            return imp_mod.is_parseable(candidate)
        except Exception:
            return False

    def load(self, path: PathLike, **nep_options):
        """Load NEP results for ``path`` and prompt for importer options if needed."""
        candidate = as_path(path)

        inst = NepTrainResultData.from_path(str(candidate), **nep_options)

        imp_mod = importlib.import_module('.importers', __package__)
        lmp_imp = getattr(imp_mod, 'LammpsDumpImporter', None)
        if lmp_imp is not None and lmp_imp().matches(candidate):
            from .lammps_dump import (
                DumpImportCancelled,
                ElementSuggestion,
                LammpsDumpError,
                remember_dump_settings,
                remembered_dump_settings,
                suggest_element_mapping,
            )

            try:
                suggestion = suggest_element_mapping(candidate)
            except (LammpsDumpError, OSError):
                # Leave the detailed frame/IO error to the importer itself.
                suggestion = None
            if suggestion is not None:
                types = tuple(int(value) for value in suggestion.probe.types)
                signature = suggestion.probe.signatures[0] if suggestion.probe.signatures else ()
                needs_prompt = bool(suggestion.missing)
                overrides = None
                saved = remembered_dump_settings(types, signature=signature)
                if saved is not None and needs_prompt:
                    overrides = saved.overrides
                    merged = dict(suggestion.mapping)
                    for type_id, symbol in saved.element_map.items():
                        merged.setdefault(type_id, symbol)
                    suggestion = ElementSuggestion(
                        suggestion.probe,
                        merged,
                        tuple(type_id for type_id in types if type_id not in merged),
                    )
                mapping = dict(suggestion.mapping)
                options = None
                if needs_prompt:
                    options = self._prompt_element_mapping(suggestion, overrides)
                    if options is None:
                        raise DumpImportCancelled("LAMMPS dump import cancelled by user")
                    mapping.update(options.element_map)
                    overrides = options.overrides
                    if options.remember:
                        remember_dump_settings(
                            mapping, signature=signature, overrides=overrides
                        )
                if mapping or options is not None or overrides is not None:
                    values = {"element_map": mapping}
                    if overrides is not None:
                        values["column_overrides"] = overrides
                    if options is not None:
                        values.update(
                            unwrap=bool(options.unwrap),
                            keep_extra=bool(options.keep_extra),
                            strict=bool(options.strict),
                        )
                    existing = getattr(inst, '_import_options', {})
                    setattr(inst, '_import_options', {**existing, **values})

        return inst

    @staticmethod
    def _prompt_element_mapping(suggestion, overrides=None):
        """Invoke the registered dump-import prompt handler or fail in headless mode."""
        handler = get_dump_import_prompt_handler()
        if handler is None:
            from .lammps_dump import LammpsDumpError

            missing = tuple(getattr(suggestion, "missing", ()) or ())
            missing_text = (
                ", ".join(str(value) for value in missing)
                if missing
                else "unknown"
            )
            raise LammpsDumpError(
                f"Missing element mapping for LAMMPS dump atom type(s) ({missing_text}) "
                "in headless/CLI mode; pass an explicit element_map."
            )
        return handler(suggestion, overrides)


register_result_loader(DeepmdFolderLoader())
register_result_loader(TaceXYZLoader())
register_result_loader(NepModelTypeLoader("nep_train", {0, 3}, NepTrainResultData))
register_result_loader(NepModelTypeLoader("nep_dipole", {1}, NepDipoleResultData))
register_result_loader(NepModelTypeLoader("nep_polar", {2}, NepPolarizabilityResultData))
register_result_loader(OtherLoader())
