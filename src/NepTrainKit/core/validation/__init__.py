"""Model validation against sealed DFT benchmark sets.

* :mod:`.adapters`  – formal multi-MLIP adapter boundary (NEP live + offline MLIPs)
* :mod:`.library`   – where managed data lives (one relocatable folder)
* :mod:`.protocols` – one class per property (EOS, generic E/F/V, ...)
* :mod:`.service`   – capture models, import sets, evaluate, scorecard
"""

from .adapters import (
    ModelAdapter,
    ModelArtifactInfo,
    NepModelAdapter,
    OfflineModelAdapter,
    find_supported_model_files,
    get_model_adapter,
    inspect_model_bytes,
    list_model_adapters,
    register_model_adapter,
)
from .library import FileRef, Library, get_library, resolve_library_root
from .protocols.base import ModelCapabilities
from .service import (
    SetRejectedError,
    SetTooLargeError,
    ValidationService,
    find_model_files,
    parse_model_header,
)

__all__ = [
    "FileRef",
    "Library",
    "ModelAdapter",
    "ModelArtifactInfo",
    "ModelCapabilities",
    "NepModelAdapter",
    "OfflineModelAdapter",
    "SetRejectedError",
    "SetTooLargeError",
    "ValidationService",
    "find_model_files",
    "find_supported_model_files",
    "get_library",
    "get_model_adapter",
    "inspect_model_bytes",
    "list_model_adapters",
    "parse_model_header",
    "register_model_adapter",
    "resolve_library_root",
]
