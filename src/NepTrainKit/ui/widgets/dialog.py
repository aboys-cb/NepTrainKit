#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backward-compatible re-export facade for dialog widgets.

Dialog implementations are split by domain under ``NepTrainKit.ui.widgets.dialogs``.
"""

from NepTrainKit.core import MessageManager
from NepTrainKit.ui.dialogs import call_path_dialog
from .dialogs import (
    AdvancedModelSearchDialog,
    ArrowMessageBox,
    DFTD3MessageBox,
    EditInfoMessageBox,
    ExportFormatMessageBox,
    FramelessDialog,
    GetFloatMessageBox,
    GetIntMessageBox,
    GetStrMessageBox,
    IndexSelectMessageBox,
    InputInfoMessageBox,
    LatticeRangeSelectMessageBox,
    ModelInfoMessageBox,
    ProgressDialog,
    ProjectInfoMessageBox,
    RangeSelectMessageBox,
    RenameTagMessageBox,
    ShiftEnergyDialogValues,
    ShiftEnergyMessageBox,
    SparseMessageBox,
    TagEditDialog,
    TagManageDialog,
    TrainingOverlayDialog,
    _TrainingOverlayResultData,
    _optional_float,
)
from .dialogs.training_overlay import create_result_canvas, resolve_canvas_host_widget
from .distribution import DistributionExplorerWidget, DistributionInspectorMessageBox
from .periodic_table import PeriodicTableDialog

__all__ = [
    "AdvancedModelSearchDialog",
    "ArrowMessageBox",
    "DFTD3MessageBox",
    "DistributionExplorerWidget",
    "DistributionInspectorMessageBox",
    "EditInfoMessageBox",
    "ExportFormatMessageBox",
    "FramelessDialog",
    "GetFloatMessageBox",
    "GetIntMessageBox",
    "GetStrMessageBox",
    "IndexSelectMessageBox",
    "InputInfoMessageBox",
    "LatticeRangeSelectMessageBox",
    "ModelInfoMessageBox",
    "PeriodicTableDialog",
    "ProgressDialog",
    "ProjectInfoMessageBox",
    "RangeSelectMessageBox",
    "RenameTagMessageBox",
    "ShiftEnergyDialogValues",
    "ShiftEnergyMessageBox",
    "SparseMessageBox",
    "TagEditDialog",
    "TagManageDialog",
    "TrainingOverlayDialog",
    "_TrainingOverlayResultData",
    "_optional_float",
]
