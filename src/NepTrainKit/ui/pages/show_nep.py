#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/10/17 13:38
# @email    : 1747193328@qq.com
from pathlib import Path
import traceback

from loguru import logger
import numpy as np
from PySide6.QtCore import QEvent, QSize, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLayout,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    ComboBox,
    DotInfoBadge,
    FluentIcon,
    HyperlinkLabel,
    InfoBadge,
    MessageBox,
    PrimaryPushButton,
    RoundMenu,
    SpinBox,
    StateToolTip,
    SubtitleLabel,
    ToolButton,
    ToolTipFilter,
    ToolTipPosition,
    TransparentDropDownToolButton,
    TransparentToolButton,
    setFont,
)

from NepTrainKit import palette
from NepTrainKit.config import Config
from NepTrainKit.core import MessageManager
from NepTrainKit.core.audit import analyze_structure_phase
from NepTrainKit.core.io import (
    DeepmdResultData,
    NepTrainResultData,
    ResultData,
    TaceResultData,
    load_result_data,
    matches_result_loader,
)
from NepTrainKit.core.io.lammps_dump import DumpImportCancelled
from NepTrainKit.core.io.nep import (
    WardReferenceResultData,
    associated_nep_model,
    compatible_default_nep_model,
)
from NepTrainKit.core.precision import get_export_significant_digits
from NepTrainKit.core.structure import write_structures_extxyz_atomic
from NepTrainKit.core.structure_inspection import inspect_structure
from NepTrainKit.core.types import CanvasMode
from NepTrainKit.core.validation.library import (
    VIEWER_DEFAULT_MODEL_OPTION as _DEFAULT_NEP_MODEL,
    VIEWER_MODEL_SECTION,
    sha256_file,
)
from NepTrainKit.paths import get_bundled_nep89_path
from NepTrainKit.ui.canvas.canvas_factory import (
    create_structure_plot,
    resolve_canvas_host_widget,
    supports_structure_arrows,
)
from NepTrainKit.ui.controllers import StructureFilterController
from NepTrainKit.ui.dialogs import call_path_dialog, defer_if_popup_active
from NepTrainKit.ui.messages import translate_runtime_error, translate_runtime_message
from NepTrainKit.ui.threads import BackgroundTask, run_in_thread
from NepTrainKit.ui.views import (
    NepDisplayGraphicsToolBar,
    NepResultPlotWidget,
    StructureInfoWidget,
    StructureToolBar,
)
from NepTrainKit.ui.views.show_nep import (
    RESULT_DATA_FILE_FILTER,
    _ARROW_DFT_FORCE,
    _ARROW_DFT_MFORCE,
    _ARROW_FORCE_ERROR,
    _ARROW_MFORCE_ERROR,
    _ARROW_ML_FORCE,
    _ARROW_ML_MFORCE,
    _ARROW_VECTOR_LABELS,
    _ARROW_VECTOR_SOURCES,
    _LoadCompletionRelay,
    _OUTPUTS_ONLY,
    _can_store_result_in_cache,
    _display_model_name,
    _format_provenance_status,
    _model_file_digest,
    _provenance_tooltip_lines,
    _result_cache_key,
    _set_loading_tip_content,
    actions as _actions,
    loader as _loader,
    validation_bridge as _validation_bridge,
)
from NepTrainKit.ui.widgets import (
    ArrowMessageBox,
    ExportFormatMessageBox,
    StructureFilterBar,
)

# Room for the label's own margins when eliding the dataset name.
_PATH_LABEL_PADDING = 12
StatusPillStrip = _actions.StatusPillStrip


class _ElidingHyperlinkLabel(HyperlinkLabel):
    """HyperlinkLabel that reports full-text sizeHint while shrinking cleanly to elide."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = ""

    def set_full_text(self, full_text: str) -> None:
        self._full_text = full_text
        self.updateGeometry()

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.height() or 28)

    def sizeHint(self) -> QSize:
        if not self._full_text:
            return QSize(0, 28)
        width = self.fontMetrics().horizontalAdvance(self._full_text) + _PATH_LABEL_PADDING + 2
        return QSize(width, 28)


def _menu_actions_snapshot(menu) -> list:
    """Return current menu actions for both Qt/Fluent menus and test stubs."""
    actions_attr = getattr(menu, "actions", None)
    if callable(actions_attr):
        return list(actions_attr())
    if isinstance(actions_attr, list):
        return list(actions_attr)
    return []


def _library_db_state_signature() -> tuple[object, ...]:
    """Return a cheap filesystem signature for the active validation library DB."""
    from NepTrainKit.core.validation.library import resolve_library_root

    try:
        root = resolve_library_root().resolve()
    except Exception:
        return (None,)
    stats = []
    for name in ("library.db", "library.db-wal"):
        path = root / name
        try:
            st = path.stat()
            stats.append((st.st_mtime_ns, st.st_size))
        except OSError:
            stats.append(None)
    return (str(root), tuple(stats))


def _report_dataset_load_error(error: Exception) -> None:
    """Publish dataset-load error guidance through MessageManager."""
    MessageManager.send_error_message(
        f"Failed to load dataset: {error}. "
        "If official NEP .out files already exist, keep a complete set "
        "of energy, force, virial, and stress or mforce outputs in the "
        "dataset directory."
    )


def _structure_style_signature(viewer) -> tuple[object, object, object]:
    """Return a lightweight signature for the active structure viewer style."""
    return (
        id(getattr(viewer, "show_struct_widget", None)),
        Config.get("widget", "structure_bg_color", "#FFFFFF"),
        Config.get("widget", "structure_lattice_color", "#000000"),
    )


def _validation_chip_signature(viewer) -> tuple[object, ...]:
    """Return a lightweight signature for validation chip refresh invalidation."""
    return (
        _library_db_state_signature(),
        Config.getint("validation", "suite", 0),
        getattr(viewer, "_validation_hash", None),
        getattr(viewer, "_validation_model_id", None),
        getattr(viewer, "_validation_draft", None) is not None,
    )


def _nep_combo_signature(viewer) -> tuple[object, ...]:
    """Return a lightweight signature for model combo refresh invalidation."""
    data = getattr(viewer, "nep_result_data", None)
    return (
        _library_db_state_signature(),
        Config.get("nep", _DEFAULT_NEP_MODEL),
        tuple(sorted(Config.get_section(VIEWER_MODEL_SECTION).items())),
        id(data) if data is not None else None,
        getattr(data, "data_xyz_path", None),
        getattr(data, "nep_txt_path", None),
    )


class ShowNepWidget(QWidget):
    """Visualise NEP result datasets and provide interactive structure tools.

    Parameters
    ----------
    parent : QWidget | None
        Optional owner widget that embeds this viewer.
    """

    modelRegistryChanged = Signal(int)
    statusSummaryChanged = Signal()

    _expand_arrow_vector_pair = staticmethod(_actions.expand_arrow_vector_pair)
    _copy_structure_for_display = staticmethod(_actions.copy_structure_for_display)
    _arrow_display_names = staticmethod(_actions.arrow_display_names)

    def __init__(self, parent=None):
        """Initialise plotting widgets, actions, and viewer state.

        Parameters
        ----------
        parent : QWidget | None
            Optional owner widget that embeds this viewer.
        """
        super().__init__(parent)
        self._parent = parent
        self.setObjectName("ShowNepWidget")
        self.setAcceptDrops(True)
        self.nep_result_data: ResultData
        self.nep_result_data = None  # pyright:ignore
        # Cache for NEP result datasets keyed by NEP model path
        self._nep_result_cache: dict[Path, ResultData] = {}
        self._initial_loading = False
        self.load_thread = None
        self._load_relay = None
        self._loading_data = None
        self._pending_load = None
        self._load_cancel_requested = False
        self._updating_nep_combo = False
        self._next_nep_file = None
        self._library_nep_models: dict[Path, str] = {}
        self._worker_threads: list[QThread] = []
        self._arrow_vector_lookup_cache = {}
        self._structure_mask_version_seen: int | None = None
        self._structure_content_version_seen = 0
        self._structure_canvas_fallback_warned = False
        self._pending_structure_index: int | None = None
        self._structure_update_scheduled = False
        self._structure_analysis_job_id = 0
        self._structure_analysis_cache: dict[tuple[int, int], tuple[object, object]] = {}
        self._phase_evidence_dataset_id: int | None = None
        self._phase_evidence_lookup: dict[int, object] = {}
        self._applied_structure_style_signature = None
        self._validation_chip_state_signature = None
        self._nep_combo_state_signature = None
        self._status_bar_docked = False
        self.structure_filter_controller = StructureFilterController(self)
        self._pending_structure_filter_apply: str | None = None
        self.init_action()
        self.init_ui()
        self._update_nep_model_combo(include_library=False)
        self.load_thread: QThread
        self.first_show = True

    @staticmethod
    def _attach_menu_actions(menu, actions: tuple) -> None:
        """Attach ``actions`` to ``menu`` without redundant remove/add churn."""
        existing = _menu_actions_snapshot(menu)
        action_set = set(actions)
        present = [act for act in existing if act in action_set]
        if present == list(actions):
            return
        for act in present:
            try:
                menu.removeAction(act)
            except Exception:
                pass
        for act in actions:
            menu.addAction(act)

    @staticmethod
    def _detach_menu_actions(menu, actions: tuple) -> None:
        """Remove ``actions`` from ``menu`` only when currently present."""
        existing_set = set(_menu_actions_snapshot(menu))
        for act in actions:
            if act not in existing_set:
                continue
            try:
                menu.removeAction(act)
            except Exception:
                pass

    def showEvent(self, event):
        """Attach export actions and optionally auto-load the latest dataset."""
        if hasattr(self._parent, "save_menu"):
            self._attach_menu_actions(
                self._parent.save_menu,  # pyright: ignore[attr-defined]
                (
                    self.export_all_action,
                    self.export_selected_action,
                    self.export_removed_action,
                    self.export_current_action,
                    self.export_descriptor_action,
                ),
            )

        if hasattr(self._parent, "load_menu"):
            self._attach_menu_actions(
                self._parent.load_menu,  # pyright: ignore[attr-defined]
                (self.open_file_action, self.open_ward_labels_action, self.open_folder_action),
            )

        # Refresh structure viewer style (background/lattice colors) only when config changed.
        if hasattr(self, "show_struct_widget") and hasattr(self.show_struct_widget, "apply_style_from_config"):
            style_signature = _structure_style_signature(self)
            if style_signature != getattr(self, "_applied_structure_style_signature", None):
                try:
                    self.show_struct_widget.apply_style_from_config()
                    self._applied_structure_style_signature = style_signature
                except Exception:
                    logger.debug(traceback.format_exc())

        if getattr(self, "_validation_hash", None):
            # Evaluations may have run on the model library page meanwhile.
            if _validation_chip_signature(self) != getattr(self, "_validation_chip_state_signature", None):
                self.refresh_validation_chip()
        if getattr(self, "nep_result_data", None) is not None or getattr(self, "_library_nep_models", None):
            if _nep_combo_signature(self) != getattr(self, "_nep_combo_state_signature", None):
                self._update_nep_model_combo()
        if getattr(self, "first_show", False):
            auto_load_config = Config.getboolean("widget", "auto_load", False)
            if not auto_load_config:
                return
            self.first_show = False
            path = list(Path("./").glob("*.xyz"))
            if path:
                self.set_work_path(path[0].absolute().as_posix())

    def hideEvent(self, event):
        """Remove exported actions from the parent menus when hidden."""
        if hasattr(self._parent, "save_menu"):
            self._detach_menu_actions(
                self._parent.save_menu,  # pyright: ignore[attr-defined]
                (
                    self.export_all_action,
                    self.export_selected_action,
                    self.export_removed_action,
                    self.export_current_action,
                    self.export_descriptor_action,
                ),
            )

        if hasattr(self._parent, "load_menu"):
            self._detach_menu_actions(
                self._parent.load_menu,  # pyright: ignore[attr-defined]
                (self.open_file_action, self.open_ward_labels_action, self.open_folder_action),
            )

    def init_action(self):
        """Create reusable actions shared with the host application."""
        self.open_file_action = Action(QIcon(":/images/src/images/open.svg"), self.tr("Open File…"))
        self.open_file_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(lambda: self.open_file())
        )
        self.open_ward_labels_action = Action(
            QIcon(":/images/src/images/open.svg"), self.tr("Open XYZ labels for Ward…")
        )
        self.open_ward_labels_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(lambda: self.open_ward_labels())
        )

        self.open_folder_action = Action(QIcon(":/images/src/images/open.svg"), self.tr("Open Folder…"))
        self.open_folder_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(lambda: self.open_folder())
        )

        self.export_all_action = Action(QIcon(":/images/src/images/export1.svg"), self.tr("Export All…"))
        self.export_all_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(lambda: self.export_all_structures())
        )

        self.export_selected_action = Action(
            QIcon(":/images/src/images/export1.svg"),
            self.tr("Export Selected ({selected})…").format(selected=0),
        )
        self.export_selected_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: self.export_selected_structures()
            )
        )

        self.export_removed_action = Action(
            QIcon(":/images/src/images/export1.svg"),
            self.tr("Export Removed ({removed})…").format(removed=0),
        )
        self.export_removed_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: self.export_removed_structures()
            )
        )

        self.export_current_action = Action(
            QIcon(":/images/src/images/export1.svg"),
            self.tr("Export Active ({active})…").format(active=0),
        )
        self.export_current_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(
                lambda: self.export_active_structures()
            )
        )

        self.export_descriptor_action = Action(
            QIcon(":/images/src/images/export.svg"),
            self.tr("Export Selected Descriptors ({selected})…").format(selected=0),
        )
        self.export_descriptor_action.triggered.connect(
            lambda _checked=False: defer_if_popup_active(self.export_selected_descriptors)
        )

        self._refresh_export_actions()

    def _create_empty_hint(self, parent) -> QWidget:
        """Build the placeholder shown over the plot area before any data loads."""
        hint = QWidget(parent)
        hint.setObjectName("showNepEmptyHint")
        hint.setStyleSheet("QWidget#showNepEmptyHint { background: transparent; }")
        layout = QVBoxLayout(hint)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(10)
        title = SubtitleLabel(self.tr("No dataset loaded"), hint)
        detail = CaptionLabel(
            self.tr("Open a train.xyz / NEP result directory, or drag files here."),
            hint,
        )
        detail.setStyleSheet(f"color:{palette.TEXT_SECONDARY};")
        open_button = PrimaryPushButton(FluentIcon.FOLDER, self.tr("Open data"), hint)
        open_button.clicked.connect(self.open_file)
        for widget in (title, detail):
            layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(6)
        layout.addWidget(open_button, 0, Qt.AlignmentFlag.AlignHCenter)
        return hint

    def init_ui(self):
        """Construct canvases, toolbars, and datasets controls for the viewer."""
        self.gridLayout = QGridLayout(self)
        self.gridLayout.setObjectName("show_nep_gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(0)

        self.struct_widget = QWidget(self)
        self.struct_widget_layout = QGridLayout(self.struct_widget)
        self.show_struct_widget, fallback = create_structure_plot(CanvasMode.VISPY, self.struct_widget)
        struct_host = resolve_canvas_host_widget(self.show_struct_widget)
        struct_host.setStyleSheet(
            f"background-color: {palette.SURFACE}; "
            "border: 1px solid rgba(15, 23, 42, 0.045); border-radius: 8px;"
        )
        self.struct_widget_layout.addWidget(struct_host, 1, 0, 1, 1)
        if fallback and not self._structure_canvas_fallback_warned:
            MessageManager.send_warning_message(
                "VisPy 3D structure canvas failed to initialize; switched to read-only placeholder. Try enabling Software OpenGL rendering in Settings."
            )
            self._structure_canvas_fallback_warned = True
        self.structure_toolbar = StructureToolBar(self.struct_widget)
        self.structure_toolbar.showBondSignal.connect(self.show_struct_widget.set_show_bonds)
        self.structure_toolbar.orthoViewSignal.connect(self.show_struct_widget.set_projection)
        self.structure_toolbar.autoViewSignal.connect(self.show_struct_widget.set_auto_view)
        self.structure_toolbar.exportSignal.connect(self.export_single_struct)
        self.structure_toolbar.arrowSignal.connect(self.show_arrow_dialog)
        self._update_structure_arrow_availability()
        if hasattr(self.structure_toolbar, "rejectToggledSignal"):
            self.structure_toolbar.rejectToggledSignal.connect(self._toggle_reject_current)
        if hasattr(self.structure_toolbar, "dropRejectSignal"):
            self.structure_toolbar.dropRejectSignal.connect(self._drop_all_reject)

        self.struct_info_widget = StructureInfoWidget(self.struct_widget)
        self.struct_widget_layout.addWidget(self.structure_toolbar, 0, 0, 1, 1)
        self.struct_widget_layout.addWidget(self.struct_info_widget, 2, 0, 1, 1)

        self.struct_widget_layout.setRowStretch(1, 1)
        self.struct_widget_layout.setSpacing(8)
        self.struct_widget_layout.setContentsMargins(6, 8, 10, 8)

        self.plot_widget = QWidget(self)
        self.plot_widget_layout = QGridLayout(self.plot_widget)
        self.plot_widget_layout.setSpacing(8)
        self.plot_widget_layout.setContentsMargins(10, 8, 6, 8)
        self.graph_widget = NepResultPlotWidget(self.plot_widget)
        self.graph_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.graph_toolbar = NepDisplayGraphicsToolBar(self.plot_widget)
        self.graph_widget.set_tool_bar(self.graph_toolbar)
        self.graph_toolbar.trainingSetCheckSignal.connect(self.open_training_set_audit)
        self.graph_toolbar.sendToMakeDatasetSignal.connect(
            self.send_selected_structures_to_make_dataset
        )

        frame = QFrame(self.plot_widget)
        frame_layout = QHBoxLayout(frame)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        self.structure_filter_bar = StructureFilterBar(frame)
        self.structure_filter_bar.specChanged.connect(self._on_structure_filter_spec_changed)
        self.structure_filter_bar.previewRequested.connect(self._preview_structure_filter)
        self.structure_filter_bar.applyRequested.connect(self._apply_structure_filter_result)
        self.structure_filter_controller.stateChanged.connect(self._on_structure_filter_state_changed)
        self.structure_filter_controller.previewReady.connect(self._on_structure_filter_preview_ready)
        self.structure_filter_controller.previewFailed.connect(self._on_structure_filter_preview_failed)
        self.structure_filter_controller.set_plot_context_provider(
            self._active_plot_query_context
        )
        self.graph_widget.activePlotChanged.connect(self._on_filter_plot_changed)
        frame_layout.addWidget(self.structure_filter_bar, 1)
        # Scoped to this page so the dataset page can keep its own Ctrl+F.
        self.structure_filter_shortcut = QShortcut(
            QKeySequence(QKeySequence.StandardKey.Find),
            self,
            context=Qt.ShortcutContext.WidgetWithChildrenShortcut,
        )
        self.structure_filter_shortcut.activated.connect(self._on_filter_edit_clicked)

        self.plot_widget_layout.addWidget(self.graph_toolbar, 0, 0, 1, 2)
        self.plot_widget_layout.addWidget(frame, 1, 0, 1, 2)
        self.plot_widget_layout.addWidget(self.graph_widget, 2, 0, 1, 2)
        self.empty_hint = self._create_empty_hint(self.plot_widget)
        self.plot_widget_layout.addWidget(self.empty_hint, 2, 0, 1, 2)
        self.plot_widget_layout.setRowStretch(2, 1)
        self.plot_widget_layout.setColumnStretch(0, 1)
        self.plot_widget_layout.setColumnStretch(1, 0)

        # Unified full-width workspace bottom status bar (Left: Source & Model,
        # Center: Frame/Selection Counters, Right: Current-Frame Navigator).
        self.status_bar = QFrame(self)
        self.status_bar.setObjectName("unifiedWorkspaceStatusBar")
        self.status_bar.setFixedHeight(40)
        self._apply_status_bar_style()
        self.status_bar_layout = QHBoxLayout(self.status_bar)
        self.status_bar_layout.setContentsMargins(16, 4, 16, 4)
        self.status_bar_layout.setSpacing(10)

        # Left Zone: Dataset source path, potential switcher, and validation status chip.
        self.path_container = QWidget(self.status_bar)
        self.path_container.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.path_container_layout = QHBoxLayout(self.path_container)
        self.path_container_layout.setContentsMargins(0, 0, 0, 0)
        self.path_container_layout.setSpacing(0)
        self.path_container_layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.path_label = _ElidingHyperlinkLabel(self.path_container)
        setFont(self.path_label, 12)
        self.path_label.setFixedHeight(28)
        # The file name gives way first: it shrinks and elides when space is tight.
        self.path_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.path_label.installEventFilter(self)
        self.path_label.hide()

        self._path_model_sep_box = QWidget(self.path_container)
        self._path_model_sep_box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        path_sep_layout = QHBoxLayout(self._path_model_sep_box)
        path_sep_layout.setContentsMargins(5, 0, 5, 0)
        path_sep_layout.setSpacing(0)
        path_sep_line = QFrame(self._path_model_sep_box)
        path_sep_line.setFrameShape(QFrame.Shape.NoFrame)
        path_sep_line.setFixedSize(1, 14)
        path_sep_line.setStyleSheet(f"background-color: {palette.BORDER}; border: none;")
        path_sep_layout.addWidget(path_sep_line, 0, Qt.AlignmentFlag.AlignCenter)
        self._path_model_sep_box.hide()

        self.nep_model_combo = ComboBox(self.path_container)
        self.nep_model_combo.setAccessibleName(self.tr("Potential"))
        self.nep_model_combo.setPlaceholderText(self.tr("View data only"))
        self.nep_model_combo.setFixedWidth(164)
        self.nep_model_combo.setFixedHeight(28)
        self.nep_model_combo.installEventFilter(ToolTipFilter(self.nep_model_combo, 300, ToolTipPosition.TOP))
        self.nep_model_combo.pressed.connect(self._update_nep_model_combo)
        self.nep_model_combo.currentIndexChanged.connect(self._on_nep_model_changed)
        self.default_model_button = TransparentToolButton(FluentIcon.PIN, self.path_container)
        self.default_model_button.setFixedSize(28, 28)
        self.default_model_button.installEventFilter(
            ToolTipFilter(self.default_model_button, 300, ToolTipPosition.TOP)
        )
        self.default_model_button.clicked.connect(self._toggle_default_potential)
        self.default_model_button.setEnabled(False)

        # Always visible but compact: an icon with a status badge beside the model switcher.
        self.validation_button = TransparentDropDownToolButton(FluentIcon.CERTIFICATE, self.path_container)
        self.validation_button.setFixedHeight(28)
        self.validation_button.installEventFilter(ToolTipFilter(self.validation_button, 300, ToolTipPosition.TOP))
        self.validation_menu = RoundMenu(parent=self.path_container)
        self.validation_status_action = Action(FluentIcon.CERTIFICATE, "", self.validation_menu)
        self.validation_status_action.setEnabled(False)
        self.validation_star_action = Action(FluentIcon.HEART, self.tr("Star this version"), self.validation_menu)
        self.validation_save_action = Action(FluentIcon.SAVE, self.tr("Save to project…"), self.validation_menu)
        self.validation_save_action.triggered.connect(self.save_validation_model)
        self.validation_star_action.triggered.connect(self.toggle_validation_star)
        self.validation_scorecard_action = Action(FluentIcon.LIBRARY, self.tr("Open scorecard"), self.validation_menu)
        self.validation_scorecard_action.triggered.connect(self.open_validation_scorecard)
        self.validation_menu.addAction(self.validation_status_action)
        self.validation_menu.addSeparator()
        self.validation_menu.addActions(
            [self.validation_save_action, self.validation_star_action, self.validation_scorecard_action]
        )
        self.validation_button.setMenu(self.validation_menu)

        self._validation_badge_slot = QWidget(self.path_container)
        self._validation_badge_slot.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        badge_slot_layout = QHBoxLayout(self._validation_badge_slot)
        badge_slot_layout.setContentsMargins(0, 0, 0, 0)
        badge_slot_layout.setSpacing(2)
        badge_slot_layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        self.validation_count_badge = InfoBadge.error("0", parent=self._validation_badge_slot)
        self.validation_count_badge.hide()
        self.validation_dot_badge = DotInfoBadge.info(parent=self._validation_badge_slot)
        self.validation_dot_badge.hide()
        badge_slot_layout.addWidget(
            self.validation_count_badge,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        badge_slot_layout.addWidget(
            self.validation_dot_badge,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )
        self._validation_badge_slot.hide()
        self._validation_model_id = None
        self._validation_draft = None
        self._validation_hash = None
        self._validation_library_root = None
        self._validation_library_changed = False
        self._validation_status = None
        self._validation_starred = False
        self.refresh_validation_chip()

        self.path_container_layout.addWidget(self.path_label, 1)
        self.path_container_layout.addWidget(self._path_model_sep_box, 0, Qt.AlignmentFlag.AlignVCenter)
        self.path_container_layout.addWidget(self.nep_model_combo, 0)
        self.path_container_layout.addSpacing(4)
        self.path_container_layout.addWidget(self.default_model_button, 0)
        self.path_container_layout.addSpacing(2)
        self.path_container_layout.addWidget(self.validation_button, 0)
        self.path_container_layout.addWidget(self._validation_badge_slot, 0, Qt.AlignmentFlag.AlignVCenter)

        # Center Zone: Real QSS counter pills + hidden compatibility label.
        self.dataset_pills_strip = StatusPillStrip(self.status_bar, spacing=6)
        self.dataset_info_label = BodyLabel(self.status_bar)
        self.dataset_info_label.setFixedHeight(28)
        self.dataset_info_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.dataset_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dataset_info_label.setTextFormat(Qt.TextFormat.RichText)
        self.dataset_info_label.setStyleSheet(f"color: {palette.TEXT_SECONDARY}; font-size: 12px;")
        self.dataset_info_label.hide()

        # Right Zone: Unified current-frame navigator and playback controls.
        self.struct_index_widget = QWidget(self.status_bar)
        self.struct_index_widget.setObjectName("structureNavigatorBar")
        self.struct_index_widget_layout = QHBoxLayout(self.struct_index_widget)
        self.struct_index_widget_layout.setContentsMargins(0, 0, 0, 0)
        self.struct_index_widget_layout.setSpacing(6)
        self.struct_index_label = CaptionLabel(self.struct_index_widget)
        self.struct_index_label.setText(self.tr("Original index"))

        self.struct_index_spinbox = SpinBox(self.struct_index_widget)
        self.struct_index_spinbox.setFixedWidth(84)
        self.struct_index_spinbox.setFixedHeight(28)
        self.struct_index_spinbox.setAlignment(Qt.AlignCenter)
        self.struct_index_spinbox.setAccessibleName(self.tr("Original structure index"))
        self.struct_index_spinbox.setSymbolVisible(False)
        self.struct_index_spinbox.setMinimum(0)
        self.struct_index_spinbox.setMaximum(0)
        self.struct_count_label = CaptionLabel(self.tr("/ 0 frames"), self.struct_index_widget)
        self.previous_structure_button = ToolButton(FluentIcon.LEFT_ARROW, self.struct_index_widget)
        self.previous_structure_button.setFixedSize(28, 28)
        self.previous_structure_button.setToolTip(self.tr("Previous structure"))
        self.previous_structure_button.setAccessibleName(self.tr("Previous structure"))
        self.previous_structure_button.clicked.connect(self.to_last_structure)
        self.next_structure_button = ToolButton(FluentIcon.RIGHT_ARROW, self.struct_index_widget)
        self.next_structure_button.setFixedSize(28, 28)
        self.next_structure_button.setToolTip(self.tr("Next structure"))
        self.next_structure_button.setAccessibleName(self.tr("Next structure"))
        self.next_structure_button.clicked.connect(self.to_next_structure)
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.play_show_structures)

        self.auto_switch_button = TransparentToolButton(FluentIcon.PLAY, self.struct_index_widget)
        self.auto_switch_button.setFixedSize(28, 28)
        self.auto_switch_button.setToolTip(self.tr("Play structures"))
        self.auto_switch_button.setAccessibleName(self.tr("Play structures"))
        self.auto_switch_button.clicked.connect(self.start_play)
        self.auto_switch_button.setCheckable(True)

        self.struct_index_widget_layout.addWidget(self.struct_index_label)
        self.struct_index_widget_layout.addWidget(self.previous_structure_button)
        self.struct_index_widget_layout.addWidget(self.struct_index_spinbox)
        self.struct_index_widget_layout.addWidget(self.struct_count_label)
        self.struct_index_widget_layout.addWidget(self.next_structure_button)
        self.struct_index_widget_layout.addWidget(self.auto_switch_button)
        self.struct_index_spinbox.valueChanged.connect(self.show_current_structure)
        self.graph_widget.structureIndexChanged.connect(self.struct_index_spinbox.setValue)

        self._status_sep_left = self._create_status_separator(self.status_bar)
        self._status_sep_right = self._create_status_separator(self.status_bar)
        self._status_sep_left.hide()
        self._status_sep_right.hide()
        self.status_bar_layout.addWidget(self.path_container, 0)
        self.status_bar_layout.addStretch(1)
        self.status_bar_layout.addWidget(self._status_sep_left, 0)
        self.status_bar_layout.addWidget(self.dataset_pills_strip, 0)
        self.status_bar_layout.addWidget(self._status_sep_right, 0)
        self.status_bar_layout.addStretch(1)
        self.status_bar_layout.addWidget(self.struct_index_widget, 0)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setHandleWidth(4)
        self.splitter.addWidget(self.plot_widget)
        self.splitter.addWidget(self.struct_widget)
        for pane in (self.plot_widget, self.struct_widget):
            pane_policy = pane.sizePolicy()
            pane_policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
            pane.setSizePolicy(pane_policy)
        self.struct_widget.setMinimumWidth(460)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setSizes([690, 460])
        self.splitter.setStretchFactor(0, 60)
        self.splitter.setStretchFactor(1, 40)
        self.gridLayout.addWidget(self.splitter, 0, 0, 1, 1)
        self.gridLayout.addWidget(self.status_bar, 1, 0, 1, 1)
        self.gridLayout.setRowStretch(0, 1)
        self.gridLayout.setRowStretch(1, 0)
        self._refresh_export_actions()

    @staticmethod
    def _create_status_separator(parent: QWidget) -> QFrame:
        """Create a subtle vertical divider between unified status bar zones."""
        sep = QFrame(parent)
        sep.setFrameShape(QFrame.Shape.NoFrame)
        sep.setFixedSize(1, 18)
        sep.setStyleSheet(f"background-color: {palette.BORDER}; border: none;")
        return sep

    def _apply_status_bar_style(self) -> None:
        """Style ``status_bar`` cleanly for standalone vs main-window docked use."""
        if getattr(self, "_status_bar_docked", False):
            self.status_bar.setStyleSheet(
                "QFrame#unifiedWorkspaceStatusBar { background-color: transparent; border: none; }"
            )
            return
        self.status_bar.setStyleSheet(
            f"QFrame#unifiedWorkspaceStatusBar {{"
            f"background-color: {palette.SURFACE};"
            f"border-top: 1px solid {palette.BORDER};"
            f"}}"
        )

    def detach_status_bar(self) -> QFrame:
        """Detach ``status_bar`` from this widget's grid so a host window can dock it."""
        if self.gridLayout.indexOf(self.status_bar) >= 0:
            self.gridLayout.removeWidget(self.status_bar)
        self._status_bar_docked = True
        self._apply_status_bar_style()
        return self.status_bar

    def attach_status_bar(self) -> None:
        """Re-attach ``status_bar`` to the bottom of this widget for standalone use."""
        self._status_bar_docked = False
        if self.status_bar.parentWidget() is not self:
            self.status_bar.setParent(self)
        if self.gridLayout.indexOf(self.status_bar) < 0:
            self.gridLayout.addWidget(self.status_bar, 1, 0, 1, 1)
        self._apply_status_bar_style()
        self.status_bar.show()

    def status_summary_snapshot(self) -> dict[str, object]:
        """Return a lightweight snapshot of dataset counts and current frame index."""
        if not self._dataset_ready():
            return {
                "loaded": False,
                "source_name": "",
                "total": 0,
                "active": 0,
                "selected": 0,
                "removed": 0,
                "rejected": 0,
                "current_frame": 0,
            }
        data = self.nep_result_data
        try:
            total = int(data.atoms_num_list.shape[0])
        except Exception:
            total = int(len(getattr(getattr(data, "structure", None), "all_data", ())))
        try:
            active = int(data.structure.now_data.shape[0])
        except Exception:
            active = 0
        try:
            removed = int(data.structure.remove_data.shape[0])
        except Exception:
            removed = 0
        try:
            selected = int(len(data.select_index))
        except Exception:
            selected = 0
        try:
            rejected = int(len(self._active_reject_indices()))
        except Exception:
            rejected = 0
        try:
            current_frame = int(self.struct_index_spinbox.value())
        except Exception:
            current_frame = 0
        source_name = ""
        template_info = getattr(self, "_path_label_template", None)
        if isinstance(template_info, tuple) and len(template_info) == 2:
            values = template_info[1]
            if isinstance(values, dict):
                source_name = str(values.get("file_name") or values.get("name") or "")
        if not source_name:
            data_path = getattr(data, "data_xyz_path", None)
            if data_path:
                source_name = Path(data_path).name
        return {
            "loaded": True,
            "source_name": source_name,
            "total": total,
            "active": active,
            "selected": selected,
            "removed": removed,
            "rejected": rejected,
            "current_frame": current_frame,
        }

    def _sync_status_counter_separators(self) -> None:
        """Show the vertical counter dividers only when counter pills are populated."""
        pills = getattr(self, "dataset_pills_strip", None)
        has_pills = bool(pills is not None and pills.has_pills())
        for sep_name in ("_status_sep_left", "_status_sep_right"):
            sep = getattr(self, sep_name, None)
            if sep is not None:
                sep.setVisible(has_pills)

    def _sync_validation_badge_slot(self) -> None:
        """Collapse the validation badge slot to zero width when no badge is active."""
        slot = getattr(self, "_validation_badge_slot", None)
        if slot is None:
            return
        count_badge = getattr(self, "validation_count_badge", None)
        dot_badge = getattr(self, "validation_dot_badge", None)
        has_badge = bool(
            (count_badge is not None and not count_badge.isHidden())
            or (dot_badge is not None and not dot_badge.isHidden())
        )
        slot.setVisible(has_badge)
        if has_badge:
            slot.adjustSize()
        path_container = getattr(self, "path_container", None)
        if path_container is not None:
            layout = path_container.layout()
            if layout is not None:
                layout.invalidate()
            path_container.updateGeometry()
        status_layout = getattr(self, "status_bar_layout", None)
        if status_layout is not None:
            status_layout.invalidate()
            status_layout.activate()

    def _set_path_label_text(self, template: str, **values: str) -> None:
        """Show the translated label, eliding only the dataset name when the footer is narrow."""
        self._path_label_template = (template, values)
        full = template.format(**values)
        self.path_label.setToolTip(full)
        if hasattr(self.path_label, "set_full_text"):
            self.path_label.set_full_text(full)
        # Slack beyond the eliding margin so a name that fits is never shortened by rounding.
        self.path_label.setMaximumWidth(
            self.path_label.fontMetrics().horizontalAdvance(full) + 2 * _PATH_LABEL_PADDING
        )
        has_text = bool(full.strip())
        self.path_label.setVisible(has_text)
        sep_box = getattr(self, "_path_model_sep_box", None)
        if sep_box is not None:
            sep_box.setVisible(has_text)
        self._elide_path_label()
        summary_signal = getattr(self, "statusSummaryChanged", None)
        if summary_signal is not None:
            try:
                summary_signal.emit()
            except RuntimeError:
                pass

    def _elide_path_label(self) -> None:
        template, values = getattr(self, "_path_label_template", ("", {}))
        metrics = self.path_label.fontMetrics()
        width = max(0, self.path_label.width() - _PATH_LABEL_PADDING)
        full = template.format(**values)
        if metrics.horizontalAdvance(full) <= width:
            self.path_label.setText(full)
            return
        wording = metrics.horizontalAdvance(template.format(**{key: "" for key in values}))
        if values and width - wording < wording:
            # Too tight for the wording too: the name matters more (the tooltip keeps both).
            name = " ".join(values.values())
            self.path_label.setText(metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, width))
            return
        room = max(0, width - wording)
        elided = {key: metrics.elidedText(value, Qt.TextElideMode.ElideMiddle, room) for key, value in values.items()}
        self.path_label.setText(template.format(**elided))

    def eventFilter(self, watched, event):
        if watched is getattr(self, "path_label", None) and event.type() == QEvent.Type.Resize:
            self._elide_path_label()
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event):
        """Accept drag events carrying file URLs for NEP datasets."""
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        for url in urls:
            try:
                path = url.toLocalFile()
            except Exception:
                continue
            if path and matches_result_loader(path):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        """Handle dropped files by loading the first NEP-compatible path."""
        urls = event.mimeData().urls()
        if not urls:
            return
        candidates: list[str] = []
        for url in urls:
            try:
                candidates.append(url.toLocalFile())
            except Exception:
                continue
        for path in candidates:
            if path and matches_result_loader(path):
                self.set_work_path(path)
                return
        MessageManager.send_info_message(self.tr("unsupported file format"))

    # ------------------------------------------------------------------
    # Thin UI hooks shared with loader / actions modules
    # ------------------------------------------------------------------

    def _confirm_replace_work_path(self) -> bool:
        box = MessageBox(
            self.tr("Confirm"),
            self.tr("A working directory already exists. Loading a new directory will erase the previous results.\nDo you want to load the new working path?"),
            self,
        )
        box.exec_()
        return box.result() != 0

    def _set_frame_count_label(self, structure_count: int) -> None:
        self.struct_count_label.setText(
            self.tr("/ {count:,} frames").format(count=structure_count)
        )

    def _publish_loaded_path_label(self, *, in_memory: bool, file_name: str, show_path: str) -> None:
        if in_memory:
            self._set_path_label_text(self.tr("Current dataset: {name}"), name=file_name)
            self.path_label.setUrl(QUrl())
        else:
            self._set_path_label_text(self.tr("Current file: {file_name}"), file_name=file_name)
            self.path_label.setUrl(QUrl.fromLocalFile(show_path))

    def _report_model_switch_error(self, error: Exception) -> None:
        MessageManager.send_error_message(self.tr("Failed to switch NEP model") + f": {error}")

    def _validate_export_scope(self, scope: str) -> bool:
        if not self._dataset_ready():
            MessageManager.send_info_message(self.tr("NEP data has not been loaded yet!"))
            return False
        data = self.nep_result_data
        if scope == "active" and len(data.structure.now_data) == 0:
            MessageManager.send_info_message(self.tr("No active structures to export."))
            return False
        if scope == "selected" and not len(data.select_index):
            MessageManager.send_info_message(self.tr("Please select some structures first!"))
            return False
        if scope == "removed" and len(data.structure.remove_data) == 0:
            MessageManager.send_info_message(self.tr("No removed structures to export."))
            return False
        return True

    def _confirm_drop_rejected(self, count: int) -> bool:
        box = MessageBox(
            self.tr("Confirm"),
            self.tr("This will delete {count} structures marked as bad.\nDo you want to continue?").format(count=count),
            self,
        )
        box.exec_()
        return box.result() != 0

    # ------------------------------------------------------------------
    # Loader delegations (ui/views/show_nep/loader.py)
    # ------------------------------------------------------------------

    def _is_busy(self) -> bool:
        return _loader.is_busy(self)

    def _dataset_ready(self) -> bool:
        return _loader.dataset_ready(self)

    def _track_worker_thread(self, thread: QThread) -> None:
        _loader.track_worker_thread(self, thread)

    @Slot()
    def _on_worker_thread_finished(self) -> None:
        _loader.on_worker_thread_finished(self)

    def _invalidate_background_jobs(self) -> None:
        _loader.invalidate_background_jobs(self)

    def _reload_with_nep_file(self, xyz_path, nep_file, *, recalculate=False):
        _loader.reload_with_nep_file(self, xyz_path, nep_file, recalculate=recalculate)

    def _restore_selection(self, indices):
        _loader.restore_selection(self, indices)

    def _restore_reject(self, indices):
        _loader.restore_reject(self, indices)

    def open_file(self):
        """Prompt the user to select an XYZ result file to display."""
        _loader.open_file(
            self,
            title=self.tr("Please choose the data file"),
            file_filter=self.tr(
                "Supported data files (*.xyz *.extxyz *.traj *.dump *.lammpstrj *.lammpstraj "
                "OUTCAR OUTCAR* XDATCAR XDATCAR*);;"
                "Advanced / experimental structure files (*.out *.log *.data *.cfg input.data);;"
                "All files (*)"
            ),
        )

    def open_ward_labels(self):
        _loader.open_ward_labels(self)

    def open_folder(self):
        """Prompt the user to select a dataset folder (e.g., DeepMD/NPY directory)."""
        _loader.open_folder(self)

    def set_work_path(self, path: str, *, ward_virial_order: str | None = None):
        """Validate and load a NEP dataset from the specified path."""
        _loader.set_work_path(self, path, ward_virial_order=ward_virial_order)

    def set_dataset(self, *args, frame_index: int = 0):
        """Bind the loaded NEP dataset to visual components."""
        _loader.set_dataset(self, *args, frame_index=frame_index)

    def check_nep_result(
        self,
        path=None,
        *,
        structures=None,
        cache_outputs: bool | None = None,
        source_name: str | None = None,
        ward_virial_order: str | None = None,
    ):
        """Load NEP metadata and start the background loading thread."""
        _loader.check_nep_result(
            self,
            path,
            structures=structures,
            cache_outputs=cache_outputs,
            source_name=source_name,
            ward_virial_order=ward_virial_order,
        )

    def _queue_after_load(self, callback):
        _loader.queue_after_load(self, callback)

    def _start_result_load(self, result_data, tip, callbacks):
        _loader.start_result_load(self, result_data, tip, callbacks)

    def _finish_result_load(self, thread, relay):
        _loader.finish_result_load(self, thread, relay)

    def stop_loading(self):
        """Request cancellation; the finished signal safely releases worker state."""
        _loader.stop_loading(self)

    # ------------------------------------------------------------------
    # Model switcher & validation delegations (ui/views/show_nep/validation_bridge.py)
    # ------------------------------------------------------------------

    def _on_nep_model_changed(self, index):
        _validation_bridge.on_nep_model_changed(self, index)

    def _checked_potential(self, path: Path) -> Path:
        return _validation_bridge.checked_potential(self, path)

    def _preferred_potential(self) -> Path:
        return _validation_bridge.preferred_potential(self)

    def _nep_options_for_open(self, path: Path | None) -> dict[str, Path | bool]:
        return _validation_bridge.nep_options_for_open(self, path)

    def _update_nep_model_combo(self, *, include_library=True):
        _validation_bridge.update_nep_model_combo(self, include_library=include_library)
        if include_library:
            self._nep_combo_state_signature = _nep_combo_signature(self)

    def _select_loaded_model(self):
        _validation_bridge.select_loaded_model(self)

    def _update_default_model_button(self):
        _validation_bridge.update_default_model_button(self)

    def _toggle_default_potential(self):
        _validation_bridge.toggle_default_potential(self)

    def _associate_model_version(self) -> None:
        _validation_bridge.associate_model_version(self)

    def _validation_service(self):
        return _validation_bridge.validation_service(self)

    def refresh_validation_chip(self) -> None:
        """Update the validation badge, tooltip and the menu's status line."""
        _validation_bridge.refresh_validation_chip(self)
        ShowNepWidget._sync_validation_badge_slot(self)
        self._validation_chip_state_signature = _validation_chip_signature(self)

    def _show_validation_badge(self, badge: int | str | None) -> None:
        _validation_bridge.show_validation_badge(self, badge)
        ShowNepWidget._sync_validation_badge_slot(self)

    def open_validation_scorecard(self) -> None:
        """Open the scorecard for the model currently shown in the viewer."""
        _validation_bridge.open_validation_scorecard(self)

    def save_validation_model(self) -> None:
        _validation_bridge.save_validation_model(self)

    def toggle_validation_star(self) -> None:
        """Star or unstar the opened version; starred versions survive library clean-up."""
        _validation_bridge.toggle_validation_star(self)

    # ------------------------------------------------------------------
    # Dataset actions, exports, navigation, inspection & audit delegations
    # (ui/views/show_nep/actions.py)
    # ------------------------------------------------------------------

    def _default_export_format(self) -> str:
        return _actions.default_export_format(self)

    def _choose_export_format(self) -> tuple[str, bool, int | None] | None:
        return _actions.choose_export_format(self)

    def _refresh_export_actions(self) -> None:
        _actions.refresh_export_actions(self)

    def export_file(self):
        """Export the entire dataset (format chosen by the user)."""
        self.export_all_structures()

    def export_all_structures(self):
        """Export active and removed structures."""
        self._export_structures("all")

    def export_active_structures(self):
        """Export active structures."""
        self._export_structures("active")

    def export_selected_structures(self):
        """Export the selected structures."""
        self._export_structures("selected")

    def export_removed_structures(self):
        """Export removed structures."""
        self._export_structures("removed")

    def export_selected_descriptors(self):
        """Keep the selection that was active when the export menu was used."""
        if not self.export_descriptor_action.isEnabled() or not self._validate_export_scope("selected"):
            return
        data = self.nep_result_data
        indices = tuple(data.select_index)
        path = call_path_dialog(
            self, self.tr("Export Selected Descriptors"), "file", default_filename="export_descriptor_data.out"
        )
        if path:
            task = BackgroundTask(self, show_tip=True, title=self.tr("Exporting descriptors"))
            task.start_work(data.export_descriptor_data, path, indices=indices)

    def _export_structures(self, scope: str):
        _actions.export_structures(self, scope)

    def export_single_struct(self):
        """Backward-compatible handler used by the structure toolbar export button."""
        self.export_current_structure()

    def _export_current_xyz(self, save_file_path: str, atoms) -> None:
        """Write a single structure to an XYZ file (runs in background thread)."""
        _actions.write_current_structure_xyz(save_file_path, atoms)
        MessageManager.send_info_message(
            self.tr("File exported to: {save_file_path}").format(save_file_path=save_file_path)
        )

    def export_current_structure(self):
        """Export the currently displayed structure in either XYZ or deepmd/npy."""
        _actions.export_current_structure(self)

    def _navigation_indices(self):
        return _actions.navigation_indices(self)

    def to_last_structure(self):
        _actions.to_last_structure(self)

    def to_next_structure(self):
        """Advance once and report whether playback has reached its end."""
        return _actions.to_next_structure(self)

    def _stop_playback(self):
        _actions.stop_playback(self)

    def start_play(self):
        """Toggle automatic iteration of structures in the viewer."""
        _actions.start_play(self)

    def play_show_structures(self):
        """Advance playback and stop when the end of the dataset is reached."""
        _actions.play_show_structures(self)

    def _update_structure_arrow_availability(self) -> None:
        _actions.update_structure_arrow_availability(self)

    def _get_arrow_source_dataset(self, candidate_names: tuple[str, ...]):
        return _actions.get_arrow_source_dataset(self, candidate_names)

    def _arrow_vector_lookup(self, dataset):
        return _actions.arrow_vector_lookup(self, dataset)

    def _extract_arrow_vector_pair(self, dataset, structure_index: int, atom_count: int):
        return _actions.extract_arrow_vector_pair(self, dataset, structure_index, atom_count)

    def _inject_ml_arrow_vectors(self, structure, structure_index: int) -> None:
        _actions.inject_ml_arrow_vectors(self, structure, structure_index)

    def show_arrow_dialog(self):
        """Configure vector arrow overlays for the current structure."""
        if not supports_structure_arrows(getattr(self, "show_struct_widget", None)):
            MessageManager.send_info_message(
                self.tr("Arrow overlay is unavailable for current structure canvas backend.")
            )
            return
        props = _actions.available_arrow_vector_properties(self)
        if props is None:
            return
        if not props:
            MessageManager.send_info_message(self.tr("No vector data available"))
            return
        _actions.open_arrow_dialog(self, props)

    def show_current_structure(self, current_index):
        """Render the requested structure index and refresh auxiliary views."""
        _actions.show_current_structure(self, current_index)

    def _flush_current_structure_update(self):
        _actions.flush_current_structure_update(self)

    def set_phase_inventory(self, inventory, result_data=None) -> None:
        """Reuse completed Audit phase evidence in the per-frame inspector."""
        _actions.set_phase_inventory(self, inventory, result_data=result_data)

    def _phase_evidence_for_index(self, structure_index: int):
        return _actions.phase_evidence_for_index(self, structure_index)

    def _schedule_structure_analysis(self, atoms, structure_index: int) -> None:
        _actions.schedule_structure_analysis(self, atoms, structure_index)

    def _start_structure_analysis(
        self,
        atoms,
        structure_index: int,
        dataset_id: int,
        job_id: int,
    ) -> None:
        _actions.start_structure_analysis(self, atoms, structure_index, dataset_id, job_id)

    def _active_reject_indices(self) -> set[int]:
        return _actions.active_reject_indices(self)

    def _sync_reject_toolbar_state(self, structure_index: int) -> None:
        _actions.sync_reject_toolbar_state(self, structure_index)

    def _toggle_reject_current(self, checked: bool) -> None:
        _actions.toggle_reject_current(self, checked)

    def _drop_all_reject(self) -> None:
        """Delete all currently rejected active structures."""
        status = _actions.drop_all_reject(
            self,
            confirm_callback=self._confirm_drop_rejected,
            notify=False,
        )
        if status == "not_loaded":
            MessageManager.send_info_message(self.tr("NEP data has not been loaded yet!"))
        elif status == "empty":
            MessageManager.send_info_message(self.tr("No bad structures tagged."))
        elif status == "failed":
            MessageManager.send_error_message(self.tr("Failed to delete rejected structures."))

    def _get_completer_max_items(self) -> int:
        return _actions.get_completer_max_items(self)

    def _update_structure_filter_suggestions(self) -> None:
        _actions.update_structure_filter_suggestions(self)

    def _on_structure_filter_spec_changed(self, spec) -> None:
        _actions.on_structure_filter_spec_changed(self, spec)

    def _preview_structure_filter(self) -> None:
        _actions.preview_structure_filter(self)

    def _on_filter_plot_changed(self) -> None:
        if self.structure_filter_controller.uses_plot_coordinates():
            self._invalidate_background_jobs()
            self.graph_widget.canvas.clear_search_highlight()
            self._preview_structure_filter()

    def _on_structure_filter_state_changed(self, state) -> None:
        _actions.on_structure_filter_state_changed(self, state)

    def _on_structure_filter_preview_ready(self, result) -> None:
        _actions.on_structure_filter_preview_ready(self, result)

    def _on_structure_filter_preview_failed(self, error) -> None:
        _actions.on_structure_filter_preview_failed(self, error)

    def _apply_structure_filter_result(self, mode: str) -> None:
        _actions.apply_structure_filter_result(self, mode)

    def _on_filter_edit_clicked(self):
        _actions.on_filter_edit_clicked(self)

    def _active_plot_query_context(self):
        return _actions.active_plot_query_context(self)

    def open_training_set_audit(self):
        """Open Training Set Audit for the currently loaded dataset."""
        _actions.open_training_set_audit(self)

    def open_phase_space_view(self, preset: str | None = None, *, color_by: str | None = None, highlight_group_id: str | None = None) -> bool:
        """Activate the interactive Phase Space scatter view in Dataset Display."""
        gw = getattr(self, "graph_widget", None)
        return bool(gw.open_phase_space(preset=preset, color_by=color_by, highlight_group_id=highlight_group_id)) if gw is not None else False

    def open_training_set_distribution(self):
        """Open the unified audit page directly on numeric distributions."""
        _actions.open_training_set_distribution(self)

    def send_selected_structures_to_make_dataset(self):
        """Send currently selected structures to Make Dataset as seed structures."""
        _actions.send_selected_structures_to_make_dataset(self)

    def run_distribution_analysis(self, request):
        """Run the existing distribution engine for the unified audit explorer."""
        return _actions.run_distribution_analysis(self, request)

    def apply_distribution_selection(self, indices, mode) -> None:
        """Apply a distribution-bin selection through the Dataset Display canvas."""
        _actions.apply_distribution_selection(self, indices, mode)

    def select_structure_indices(self, indices):
        """Replace the current selection with structure indices from Training Set Audit."""
        _actions.select_structure_indices(self, indices)

    def update_dataset_info(self):
        """Update the dataset status label with current selection metrics."""
        _actions.update_dataset_info(self)
