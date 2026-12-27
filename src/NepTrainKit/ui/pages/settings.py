#!/usr/bin/env python 
# -*- coding: utf-8 -*-
# @Time    : 2024/10/21 19:44
# @email    : 1747193328@qq.com
import os

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import QFileDialog, QWidget
 
from qfluentwidgets import SettingCardGroup, HyperlinkCard, PrimaryPushSettingCard, ExpandLayout, OptionsConfigItem, \
    OptionsValidator, EnumSerializer, SwitchSettingCard, FluentIcon, ScrollArea, SettingCard, ComboBox, \
    MessageBox, PushSettingCard

from NepTrainKit.config import Config
from NepTrainKit import palette
from NepTrainKit.core.runtime_health import RuntimeHealth, inspect_runtime_health
from NepTrainKit.i18n import (
    LANGUAGE_LABELS,
    SUPPORTED_LANGUAGES,
    localized_docs_url,
    normalize_language,
)
from NepTrainKit.logging_config import (
    DEFAULT_LOG_LEVEL,
    LOG_LEVELS,
    normalize_log_level,
    set_log_level,
)
from NepTrainKit.runtime_package import MANAGED_RUNTIME_SPEC
from NepTrainKit.ui.canvas import gl_probe
from NepTrainKit.ui.canvas.canvas_factory import normalize_canvas_type
from NepTrainKit.ui.dialogs import run_native_file_dialog
from NepTrainKit.ui.messages import MessageManager
from NepTrainKit.ui.threads import run_in_thread
from NepTrainKit.ui.widgets import MyComboBoxSettingCard, DoubleSpinBoxSettingCard, LineEditSettingCard
from NepTrainKit.ui.widgets import ColorSettingCard
from NepTrainKit.core.types import (
    ForcesMode,
    NepBackend,
    get_configured_nep_backend,
    DataPrecision,
    parse_forces_mode,
    parse_data_precision,
)
from NepTrainKit.ui.update import (
    RuntimePackageUpdateWorker,
    UpdateNEP89Woker,
    UpdateWoker,
    get_pending_update_version,
)
from NepTrainKit.version import FEEDBACK_URL, __version__, YEAR, AUTHOR


def _format_bytes(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


class SettingsWidget(ScrollArea):
    """Provide the scrollable settings page for the NEP application.

    Parameters
    ----------
    parent : QWidget
        Parent container that hosts the settings page.
    """

    def __init__(self,parent):
        """Initialise setting groups, cards, and default values.

        Parameters
        ----------
        parent : QWidget
            Parent container that hosts the settings page.
        """

        super().__init__(parent)
        self.setObjectName('SettingsWidget')
        self._library_usage_token = None
        self._library_usage_thread = None
        self._library_usage_scan_root = None
        self._cached_library_usage = None
        self.scrollWidget = QWidget()

        self.expand_layout = ExpandLayout(self.scrollWidget)

        self.personal_group = SettingCardGroup(
            self.tr('General'), self.scrollWidget)
        self.structure_group = SettingCardGroup(
            self.tr('Structure Viewer'), self.scrollWidget)
        self.data_group = SettingCardGroup(
            self.tr('Data and Export'), self.scrollWidget)
        self.make_dataset_group = SettingCardGroup(
            self.tr('Make Dataset'), self.scrollWidget)
        self.nep_group = SettingCardGroup(
            self.tr('NEP Settings'), self.scrollWidget)
        self.plot_group = SettingCardGroup(
            self.tr('Plot Settings'), self.scrollWidget)
        self.validation_group = SettingCardGroup(
            self.tr('Model Validation'), self.scrollWidget)

        force_mode = parse_forces_mode(Config.get("widget", "forces_data", ForcesMode.Raw))
        default_forces = force_mode.value

        self.optimization_forces_card = MyComboBoxSettingCard(
            OptionsConfigItem("forces", "forces", force_mode, OptionsValidator(ForcesMode), EnumSerializer(ForcesMode)),
            FluentIcon.BRUSH,
            self.tr('Force data format'),
            self.tr("Streamline data and speed up drawing"),
            texts=[
             mode.value for mode in    ForcesMode
            ],
            default=default_forces,
            parent=self.personal_group
        )
        raw_canvas_type = Config.get("widget", "canvas_type", None)
        if raw_canvas_type is not None:
            canvas_type = normalize_canvas_type(raw_canvas_type)
            if str(raw_canvas_type).strip() != canvas_type:
                Config.set("widget", "canvas_type", canvas_type)

        opengl_software = bool(Config.getboolean("widget", "opengl_software", False))
        self.opengl_software_card = SwitchSettingCard(
            FluentIcon.BRUSH,
            self.tr("Software OpenGL rendering"),
            self.tr(
                "Use software OpenGL fallback for remote desktop or unsupported GPUs (restart required)"
            ),
            parent=self.plot_group,
        )
        self.opengl_software_card.setValue(opengl_software)
        self._opengl_probe = None
        self._refresh_opengl_status_content()

        language_config = normalize_language(Config.get("ui", "language", "auto"))
        self.language_card = SettingCard(
            FluentIcon.SETTING,
            self.tr("Language"),
            self.tr("Restart NepTrainKit to apply language changes"),
            self.personal_group,
        )
        self.language_combo = ComboBox(self.language_card)
        for value in SUPPORTED_LANGUAGES:
            self.language_combo.addItem(self.tr(LANGUAGE_LABELS[value]), userData=value)
        self.language_combo.setCurrentIndex(SUPPORTED_LANGUAGES.index(language_config))
        self.language_card.hBoxLayout.addWidget(self.language_combo, 0, Qt.AlignmentFlag.AlignRight)
        self.language_card.hBoxLayout.addSpacing(16)

        log_level = normalize_log_level(
            Config.get("logging", "level", DEFAULT_LOG_LEVEL)
        )
        self.log_level_card = SettingCard(
            FluentIcon.INFO,
            self.tr("Log level"),
            self.tr(
                "Minimum level written to the console and log file; applies immediately"
            ),
            self.personal_group,
        )
        self.log_level_combo = ComboBox(self.log_level_card)
        for level in LOG_LEVELS:
            self.log_level_combo.addItem(level, userData=level)
        self.log_level_combo.setCurrentIndex(LOG_LEVELS.index(log_level))
        self.log_level_card.hBoxLayout.addWidget(
            self.log_level_combo, 0, Qt.AlignmentFlag.AlignRight
        )
        self.log_level_card.hBoxLayout.addSpacing(16)


        auto_load_config = Config.getboolean("widget","auto_load",False)

        sort_atoms_config = Config.getboolean("widget", "sort_atoms", False)

        use_group_menu_config = Config.getboolean("widget", "use_group_menu", False)

        self.auto_load_card = SwitchSettingCard(
            QIcon(":/images/src/images/auto_load.svg"),
            self.tr('Auto loading'),
            self.tr('Detect startup path data and load'),

            parent=self.personal_group
        )
        self.auto_load_card.setValue(auto_load_config)

        self.sort_atoms_card = SwitchSettingCard(
            QIcon(":/images/src/images/sort.svg"),
            self.tr('Sort atoms'),
            self.tr('Sort atoms in structures when processing cards'),
            parent=self.personal_group
        )
        self.sort_atoms_card.setValue(sort_atoms_config)

        self.use_group_menu_card = SwitchSettingCard(
            QIcon(":/images/src/images/group.svg"),
            self.tr('Use card group menu'),
            self.tr('Group cards by "group" in console menu'),
            parent=self.personal_group
        )
        self.use_group_menu_card.setValue(use_group_menu_config)
        cache_outputs = Config.getboolean("io", "cache_outputs", True)
        self.cache_outputs_card = SwitchSettingCard(
            FluentIcon.SAVE,
            self.tr('Cache output files'),
            self.tr('Cache *.out and descriptor.out for faster reload (NEP & DeepMD)'),
            parent=self.personal_group
        )
        self.cache_outputs_card.setValue(cache_outputs)

        auto_structure_evidence = Config.getboolean(
            "training_set_audit", "auto_structure_evidence", True
        )
        self.auto_structure_evidence_card = SwitchSettingCard(
            FluentIcon.SYNC,
            self.tr("Automatically analyze structure evidence"),
            self.tr(
                "After the basic dataset audit appears, analyze phases and magnetic order in the background"
            ),
            parent=self.personal_group,
        )
        self.auto_structure_evidence_card.setValue(auto_structure_evidence)

        export_digits = Config.getint("io", "export_significant_digits", 10) or 10
        self.export_digits_card = DoubleSpinBoxSettingCard(
            FluentIcon.SAVE,
            self.tr('Export significant digits'),
            self.tr('Significant digits for per-atom XYZ/extxyz values'),
            self.personal_group
        )
        self.export_digits_card.setRange(6, 17)
        self.export_digits_card.doubleSpinBox.setDecimals(0)
        self.export_digits_card.doubleSpinBox.setSingleStep(1)
        self.export_digits_card.setValue(float(export_digits))
        # Default Config_type text
        default_cfg_type = Config.get("widget", "default_config_type", "neptrainkit")
        self.default_cfg_type_card = LineEditSettingCard(
            FluentIcon.TAG,
            self.tr('Default Config_type'),
            self.tr('Tag assigned when source has no Config_type'),
            self.personal_group
        )
        self.default_cfg_type_card.setValue(default_cfg_type)
        radius_coefficient_config=Config.getfloat("widget","radius_coefficient",0.7)

        self.radius_coefficient_Card = DoubleSpinBoxSettingCard(

            FluentIcon.ALBUM,
            self.tr('Covalent radius coefficient'),
            self.tr('Coefficient used to detect bond length'),
            self.personal_group
        )
        self.radius_coefficient_Card.setValue(radius_coefficient_config)
        self.radius_coefficient_Card.setRange(0.0, 1.5)

        # NEP backend selection
        nep_backend_enum = get_configured_nep_backend()
        nep_backend_default = nep_backend_enum.value
        self.nep_backend_card = MyComboBoxSettingCard(
            OptionsConfigItem("nep", "backend", nep_backend_enum, OptionsValidator(NepBackend),
                              EnumSerializer(NepBackend)),
            QIcon(":/images/src/images/gpu.svg"),
            self.tr('NEP Backend'),
            self.tr('Select CPU/CUDA or let Auto use CUDA when available'),
            texts=[mode.value for mode in NepBackend],
            default=nep_backend_default,
            parent=self.nep_group
        )

        data_precision_default = parse_data_precision(Config.get("nep", "data_precision", DataPrecision.FLOAT32)).value
        self.data_precision_card = MyComboBoxSettingCard(
            OptionsConfigItem(
                "nep",
                "data_precision",
                DataPrecision(data_precision_default),
                OptionsValidator(DataPrecision),
                EnumSerializer(DataPrecision),
            ),
            FluentIcon.TAG,
            self.tr('Data Precision'),
            self.tr('Choose storage precision for imported DFT/structure data'),
            texts=[mode.value for mode in DataPrecision],
            default=data_precision_default,
            parent=self.nep_group
        )

        chunk_max_atoms = Config.getint("nep", "chunk_max_atoms", 100000) or 100000
        self.chunk_max_atoms_card = DoubleSpinBoxSettingCard(
            FluentIcon.SPEED_HIGH,
            self.tr('NEP Chunk Max Atoms'),
            self.tr('Maximum total atoms per prediction chunk on CPU or CUDA'),
            self.nep_group
        )
        self.chunk_max_atoms_card.setRange(1, 100000000)
        self.chunk_max_atoms_card.setValue(float(chunk_max_atoms))

        self.runtime_health_card = PrimaryPushSettingCard(
            self.tr("Refresh"),
            FluentIcon.INFO,
            self.tr("Runtime health"),
            "",
            self.nep_group,
        )
        self.runtime_update_card = PrimaryPushSettingCard(
            self.tr("Check for Updates"),
            FluentIcon.INFO,
            self.tr("{package} runtime updates").format(
                package=MANAGED_RUNTIME_SPEC.distribution
            ),
            self.tr(
                "Check PyPI for a compatible {package} wheel; updates are "
                "verified before activation"
            ).format(package=MANAGED_RUNTIME_SPEC.distribution),
            self.nep_group,
        )
        self._runtime_health = inspect_runtime_health()
        self._refresh_runtime_health_content()

        self.library_location_card = PushSettingCard(
            self.tr("Choose folder"),
            FluentIcon.FOLDER,
            self.tr("Library location"),
            "",
            self.validation_group,
        )
        self.library_cleanup_card = PrimaryPushSettingCard(
            self.tr("Clean up"),
            FluentIcon.BROOM,
            self.tr("Clean up library"),
            self.tr(
                "Forget auto-captured models unused for 30 days and delete unreferenced files; "
                "starred and baseline models are kept"
            ),
            self.validation_group,
        )

        # Plot settings defaults
        edge_color = Config.get("plot", "marker_edge_color", palette.PLOT_MARKER_EDGE)
        face_color = Config.get("plot", "marker_face_color", palette.PLOT_MARKER_FACE)
        face_alpha = Config.getint("plot", "marker_face_alpha", 0) or 0
        selected_color = Config.get("plot", "selected_color", palette.PLOT_SELECTED)
        show_color = Config.get("plot", "show_color", palette.PLOT_SHOW)
        current_color = Config.get("plot", "current_color", palette.PLOT_CURRENT)
        structure_bg_color = Config.get("widget", "structure_bg_color", "#FFFFFF")
        structure_lattice_color = Config.get("widget", "structure_lattice_color", "#000000")
        vispy_size = Config.getint("widget", "vispy_marker_size", 6) or 6
        vispy_aa = Config.getfloat("widget", "vispy_marker_antialias", 0.5) or 0.5
        current_size = Config.getint("plot", "current_marker_size", 20) or 20

        self.edge_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Scatter edge color'),
            self.tr('Default edge color for points'),
            self.plot_group
        )
        self.edge_color_card.setValue(edge_color)

        self.face_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Scatter face color'),
            self.tr('Default fill color for points'),
            self.plot_group
        )
        self.face_color_card.setValue(face_color)

        self.face_alpha_card = DoubleSpinBoxSettingCard(
            FluentIcon.ALBUM,
            self.tr('Face alpha (0-255)'),
            self.tr('Alpha channel for fill color'),
            self.plot_group
        )
        self.face_alpha_card.setRange(0, 255)
        self.face_alpha_card.setValue(float(face_alpha))

        self.vispy_size_card = DoubleSpinBoxSettingCard(
            FluentIcon.ALBUM,
            self.tr('VisPy scatter size'),
            self.tr('Marker size for VisPy canvas'),
            self.plot_group
        )
        self.vispy_size_card.setRange(1, 100)
        self.vispy_size_card.setValue(float(vispy_size))

        self.vispy_aa_card = DoubleSpinBoxSettingCard(
            FluentIcon.BRUSH,
            self.tr('VisPy antialias'),
            self.tr('Marker antialias value for VisPy (0-2)'),
            self.plot_group
        )
        self.vispy_aa_card.setRange(0.0, 2.0)
        self.vispy_aa_card.setValue(float(vispy_aa))

        self.structure_bg_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Structure background'),
            self.tr('Background color for lattice/structure viewer'),
            self.plot_group
        )
        self.structure_bg_color_card.setValue(structure_bg_color)

        self.structure_lattice_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Lattice line color'),
            self.tr('Line color for lattice edges in structure viewer'),
            self.plot_group
        )
        self.structure_lattice_color_card.setValue(structure_lattice_color)

        self.selected_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Selected color'),
            self.tr('Color for selected points'),
            self.plot_group
        )
        self.selected_color_card.setValue(selected_color)

        self.show_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Show color'),
            self.tr('Color for highlighted "show" points'),
            self.plot_group
        )
        self.show_color_card.setValue(show_color)

        self.current_color_card = ColorSettingCard(
            FluentIcon.BRUSH,
            self.tr('Current marker color'),
            self.tr('Color for the current-structure marker'),
            self.plot_group
        )
        self.current_color_card.setValue(current_color)

        self.current_size_card = DoubleSpinBoxSettingCard(
            FluentIcon.ALBUM,
            self.tr('Current marker size'),
            self.tr('Size of the current-structure ring'),
            self.plot_group
        )
        self.current_size_card.setRange(5, 100)
        self.current_size_card.setValue(float(current_size))


        self.about_group = SettingCardGroup(self.tr("About"), self.scrollWidget)
        self.help_card = HyperlinkCard(
            localized_docs_url("index.html"),
            self.tr('Open Help Page'),
            FluentIcon.HELP,
            self.tr('Help'),
            self.tr('Discover new features and learn useful tips about NepTrainKit.'),
            self.about_group
        )
        self.feedback_card = PrimaryPushSettingCard(
            self.tr("Submit Feedback"),
            FluentIcon.FEEDBACK,
            self.tr("Submit Feedback"),

            self.tr('Help us improve NepTrainKit by providing feedback.'),
            self.about_group
        )
        self.about_card = PrimaryPushSettingCard(
            self.tr('Check for Updates'),
            FluentIcon.INFO,
            self.tr("About"),
            self._base_about_description(),
            self.about_group
        )
        self.about_nep89_card = PrimaryPushSettingCard(
            self.tr('Check and update'),
            FluentIcon.INFO,
            self.tr("About NEP89"),
            self.tr("NEP official NEP89 large model"),
            self.about_group
        )
        self._refresh_about_update_content()
        self.init_layout()
        self.init_signal()

    def init_layout(self):
        """Construct the scrollable layout and register setting cards.

        Returns
        -------
        None
            All setting groups are added to the expand layout.
        """
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # self.setViewportMargins(0, 80, 0, 20)
        self.setWidget(self.scrollWidget)
        self.setWidgetResizable(True)
        self.scrollWidget.setLayout(self.expand_layout)



        self.personal_group.addSettingCard(self.language_card)
        self.personal_group.addSettingCard(self.log_level_card)
        self.personal_group.addSettingCard(self.auto_load_card)

        self.structure_group.addSettingCard(self.radius_coefficient_Card)

        self.data_group.addSettingCard(self.cache_outputs_card)
        self.data_group.addSettingCard(self.auto_structure_evidence_card)
        self.data_group.addSettingCard(self.export_digits_card)
        self.data_group.addSettingCard(self.default_cfg_type_card)

        self.make_dataset_group.addSettingCard(self.sort_atoms_card)
        self.make_dataset_group.addSettingCard(self.use_group_menu_card)

        self.nep_group.addSettingCard(self.nep_backend_card)
        self.nep_group.addSettingCard(self.data_precision_card)
        self.nep_group.addSettingCard(self.chunk_max_atoms_card)
        self.nep_group.addSettingCard(self.runtime_health_card)
        self.nep_group.addSettingCard(self.runtime_update_card)

        self.validation_group.addSettingCard(self.library_location_card)
        self.validation_group.addSettingCard(self.library_cleanup_card)

 

        self.about_group.addSettingCard(self.about_nep89_card)
        self.about_group.addSettingCard(self.help_card)
        self.about_group.addSettingCard(self.feedback_card)
        self.about_group.addSettingCard(self.about_card)



        self.expand_layout.addWidget(self.personal_group)
        # add plot setting cards into group before adding to layout
        self.plot_group.addSettingCard(self.opengl_software_card)
        self.plot_group.addSettingCard(self.optimization_forces_card)
        self.plot_group.addSettingCard(self.edge_color_card)
        self.plot_group.addSettingCard(self.face_color_card)
        self.plot_group.addSettingCard(self.face_alpha_card)
        self.plot_group.addSettingCard(self.vispy_size_card)
        self.plot_group.addSettingCard(self.vispy_aa_card)
        self.plot_group.addSettingCard(self.selected_color_card)
        self.plot_group.addSettingCard(self.show_color_card)
        self.plot_group.addSettingCard(self.current_color_card)
        self.plot_group.addSettingCard(self.current_size_card)
        self.structure_group.addSettingCard(self.structure_bg_color_card)
        self.structure_group.addSettingCard(self.structure_lattice_color_card)
        self.expand_layout.addWidget(self.plot_group)
        self.expand_layout.addWidget(self.structure_group)
        self.expand_layout.addWidget(self.data_group)
        self.expand_layout.addWidget(self.make_dataset_group)
        self.expand_layout.addWidget(self.nep_group)
        self.expand_layout.addWidget(self.validation_group)

        self.expand_layout.addWidget(self.about_group)

    def init_signal(self):
        """Connect widget signals to configuration update callbacks.

        Returns
        -------
        None
            Hooks persist user choices into the ``Config`` store.
        """
        self.opengl_software_card.checkedChanged.connect(
            lambda state: Config.set("widget", "opengl_software", state)
        )
        self.radius_coefficient_Card.valueChanged.connect(lambda value:Config.set("widget","radius_coefficient",value))
        self.optimization_forces_card.optionChanged.connect(lambda option:Config.set("widget","forces_data",option ))
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        self.log_level_combo.currentIndexChanged.connect(self._on_log_level_changed)
        self.about_card.clicked.connect(self.check_update)
        self.about_nep89_card.clicked.connect(self.check_update_nep89)
        self.runtime_health_card.clicked.connect(self.refresh_runtime_health)
        self.runtime_update_card.clicked.connect(self.check_runtime_update)
        self.library_location_card.clicked.connect(self.choose_library_location)
        self.library_cleanup_card.clicked.connect(self.clean_up_library)

        self.nep_backend_card.optionChanged.connect(lambda option: Config.set("nep", "backend", option))
        self.data_precision_card.optionChanged.connect(lambda option: Config.set("nep", "data_precision", option))
        self.chunk_max_atoms_card.valueChanged.connect(lambda value: Config.set("nep", "chunk_max_atoms", int(value)))

        self.auto_load_card.checkedChanged.connect(lambda state:Config.set("widget","auto_load",state))
        self.sort_atoms_card.checkedChanged.connect(lambda state:Config.set("widget","sort_atoms",state))
        self.use_group_menu_card.checkedChanged.connect(lambda state:Config.set("widget","use_group_menu",state))
        self.cache_outputs_card.checkedChanged.connect(lambda state: Config.set("io", "cache_outputs", state))
        self.auto_structure_evidence_card.checkedChanged.connect(
            lambda state: Config.set(
                "training_set_audit", "auto_structure_evidence", state
            )
        )
        self.export_digits_card.valueChanged.connect(lambda value: Config.set("io", "export_significant_digits", int(value)))
        self.default_cfg_type_card.textChanged.connect(lambda v: Config.set("widget", "default_config_type", v))
        # plot settings
        from NepTrainKit.ui.plot_style import Pens, Brushes
        def refresh_styles():
            Pens.update_from_config()
            Brushes.update_from_config()

        self.edge_color_card.colorChanged.connect(lambda v: (Config.set("plot", "marker_edge_color", v), refresh_styles()))
        self.face_color_card.colorChanged.connect(lambda v: (Config.set("plot", "marker_face_color", v), refresh_styles()))
        self.face_alpha_card.valueChanged.connect(lambda v: (Config.set("plot", "marker_face_alpha", int(v)), refresh_styles()))

        self.vispy_size_card.valueChanged.connect(lambda v: Config.set("widget", "vispy_marker_size", int(v)))
        self.vispy_aa_card.valueChanged.connect(lambda v: Config.set("widget", "vispy_marker_antialias", float(v)))
        self.structure_bg_color_card.colorChanged.connect(lambda v: Config.set("widget", "structure_bg_color", v))
        self.structure_lattice_color_card.colorChanged.connect(lambda v: Config.set("widget", "structure_lattice_color", v))

        self.selected_color_card.colorChanged.connect(lambda v: (Config.set("plot", "selected_color", v), refresh_styles()))
        self.show_color_card.colorChanged.connect(lambda v: (Config.set("plot", "show_color", v), refresh_styles()))
        self.current_color_card.colorChanged.connect(lambda v: (Config.set("plot", "current_color", v), refresh_styles()))
        self.current_size_card.valueChanged.connect(lambda v: Config.set("plot", "current_marker_size", int(v)))
        # self.about_card.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(RELEASES_URL)))
        self.feedback_card.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(FEEDBACK_URL)))

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_library_usage(async_scan=True)

    def closeEvent(self, event):
        self._library_usage_token = None
        thread = self._library_usage_thread
        if thread is not None and getattr(self.window(), "_thread_shutdown", None) is None:
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(2000)
            except RuntimeError:
                pass
        super().closeEvent(event)

    def _apply_library_usage_content(self, headline: str, *, env_override: bool) -> None:
        if env_override:
            footer = self.tr("Overridden by the NEPTRAINKIT_LIBRARY environment variable")
        else:
            footer = self.tr(
                "Choose a library for models and validation results. Existing files stay in their original library."
            )
        text = f"{headline}\n{footer}" if headline else footer
        self.library_location_card.button.setEnabled(not env_override)
        self.library_location_card.setContent(text)

    def refresh_library_usage(self, async_scan: bool = False) -> None:
        """Show the library folder and how much disk space it uses."""
        from NepTrainKit.core.validation.library import ENV_VAR, get_library, resolve_library_root

        env_override = bool(os.environ.get(ENV_VAR))
        if not async_scan:
            self._library_usage_token = object()
            self._library_usage_scan_root = None
            try:
                library = get_library()
                total_bytes = sum(library.usage().values())
                self._cached_library_usage = (library.root, total_bytes)
                headline = self.tr("{path} · {size} used").format(
                    path=library.root, size=_format_bytes(total_bytes)
                )
            except Exception as error:  # noqa: BLE001 - show the problem instead of failing the page
                self._cached_library_usage = None
                headline = self.tr("Library unavailable: {error}").format(error=error)
            self._apply_library_usage_content(headline, env_override=env_override)
            return

        if getattr(getattr(self.window(), "_thread_shutdown", None), "closing", False):
            return

        try:
            root = resolve_library_root().resolve()
        except Exception:  # noqa: BLE001
            root = None

        cached = self._cached_library_usage
        if cached is not None and root is not None and cached[0] == root:
            headline = self.tr("{path} · {size} used").format(
                path=cached[0], size=_format_bytes(cached[1])
            )
        else:
            headline = str(root) if root is not None else ""
        self._apply_library_usage_content(headline, env_override=env_override)

        thread = self._library_usage_thread
        try:
            scan_running = thread is not None and thread.isRunning()
        except RuntimeError:
            self._library_usage_thread = None
            scan_running = False
        if scan_running and self._library_usage_scan_root == root:
            return

        token = object()
        self._library_usage_token = token
        self._library_usage_scan_root = root

        def _scan_usage():
            library = get_library()
            return library.root, sum(library.usage().values())

        def _apply_result(result) -> None:
            if self._library_usage_token is not token:
                return
            self._library_usage_thread = None
            self._library_usage_scan_root = None
            library_root, total_bytes = result
            self._cached_library_usage = (library_root, total_bytes)
            try:
                headline_text = self.tr("{path} · {size} used").format(
                    path=library_root, size=_format_bytes(total_bytes)
                )
                self._apply_library_usage_content(
                    headline_text, env_override=bool(os.environ.get(ENV_VAR))
                )
            except RuntimeError:
                pass

        def _apply_error(message: str) -> None:
            if self._library_usage_token is not token:
                return
            self._library_usage_thread = None
            self._library_usage_scan_root = None
            self._cached_library_usage = None
            try:
                headline_text = self.tr("Library unavailable: {error}").format(error=message)
                self._apply_library_usage_content(
                    headline_text, env_override=bool(os.environ.get(ENV_VAR))
                )
            except RuntimeError:
                pass

        self._library_usage_thread = run_in_thread(
            self,
            _scan_usage,
            on_finished=_apply_result,
            on_error=_apply_error,
        )

    def choose_library_location(self) -> None:
        """Store ``validation/library_path``; the library is created there if needed."""
        from NepTrainKit.core.validation.library import CONFIG_LIBRARY_PATH, CONFIG_SECTION, ENV_VAR, Library, resolve_library_root

        if os.environ.get(ENV_VAR):
            self.refresh_library_usage()
            return

        path = run_native_file_dialog(
            QFileDialog.getExistingDirectory,
            self,
            self.tr("Choose an empty folder or an existing library"),
            str(resolve_library_root()),
        )
        if not path:
            return
        try:
            library = Library(path)
            library.database  # Validate/create the database before changing the active location.
        except Exception as error:  # noqa: BLE001
            MessageManager.send_error_message(self.tr("Cannot use this folder: {error}").format(error=error))
            return
        Config.set(CONFIG_SECTION, CONFIG_LIBRARY_PATH, str(library.root))
        self.refresh_library_usage()
        MessageManager.send_info_message(
            self.tr("Library switched. Reopen the project list or scorecard to refresh; reopen the NEP model to associate it with this library.")
        )

    def clean_up_library(self) -> None:
        """Preview garbage collection, then delete only after confirmation."""
        from NepTrainKit.core.validation import ValidationService

        service = ValidationService()
        preview = service.collect_garbage(dry_run=True)
        if not (preview["models"] or preview["objects"] or preview["results"]):
            MessageManager.send_info_message(self.tr("The library is already clean."))
            return
        box = MessageBox(
            self.tr("Clean up library"),
            self.tr(
                "Forget {models} stale auto-captured models and delete {objects} files and "
                "{results} results, freeing {size}?"
            ).format(
                models=preview["models"],
                objects=preview["objects"],
                results=preview["results"],
                size=_format_bytes(preview["bytes"]),
            ),
            self.window(),
        )
        if not box.exec():
            return
        done = service.collect_garbage(dry_run=False)
        MessageManager.send_success_message(
            self.tr("Freed {size}").format(size=_format_bytes(done["bytes"]))
        )
        self.refresh_library_usage()

    def _on_language_changed(self, index: int) -> None:
        """Persist the selected UI language."""
        value = self.language_combo.itemData(index)
        value = normalize_language(value)
        Config.set("ui", "language", value)
        MessageManager.send_info_message(
            self.tr("Language saved. Restart NepTrainKit to apply it."),
            title=self.tr("Tip"),
        )

    def _on_log_level_changed(self, index: int) -> None:
        """Persist and immediately apply the selected minimum log level."""
        level = normalize_log_level(self.log_level_combo.itemData(index))
        Config.set("logging", "level", level)
        set_log_level(level)

    def _format_opengl_status(self, probe: gl_probe.GLProbeResult | None) -> str:
        """Return a concise localized OpenGL renderer/version summary when available."""
        if probe is None or getattr(probe, "is_headless", False):
            return ""
        renderer = str(getattr(probe, "renderer", "") or "").strip()
        version = str(getattr(probe, "version", "") or "").strip()
        if probe.available:
            mode = (
                self.tr("software fallback")
                if probe.is_software
                else self.tr("hardware")
            )
            if renderer and version:
                return self.tr("Detected OpenGL: {renderer} ({version}, {mode})").format(
                    renderer=renderer,
                    version=version,
                    mode=mode,
                )
            if renderer:
                return self.tr("Detected OpenGL: {renderer} ({mode})").format(
                    renderer=renderer,
                    mode=mode,
                )
            if version:
                return self.tr("Detected OpenGL: {version} ({mode})").format(
                    version=version,
                    mode=mode,
                )
            return self.tr("Detected OpenGL: {mode}").format(mode=mode)

        reason = str(getattr(probe, "reason", "") or "").strip()
        if renderer and version:
            detail = f"{renderer} ({version})"
        else:
            detail = renderer or version
        if detail and reason:
            return self.tr("OpenGL unavailable: {detail} — {reason}").format(
                detail=detail,
                reason=reason,
            )
        if reason:
            return self.tr("OpenGL unavailable: {reason}").format(reason=reason)
        if detail:
            return self.tr("OpenGL unavailable: {detail}").format(detail=detail)
        return self.tr("OpenGL unavailable")

    def _refresh_opengl_status_content(self, *, force_refresh: bool = False) -> None:
        """Update the software-OpenGL setting card subtitle with probe diagnostics."""
        base_content = self.tr(
            "Use software OpenGL fallback for remote desktop or unsupported GPUs (restart required)"
        )
        probe = gl_probe.get_cached_opengl_probe(force_refresh=force_refresh)
        self._opengl_probe = probe
        diagnostic = self._format_opengl_status(probe)
        content = f"{base_content}\n{diagnostic}" if diagnostic else base_content
        self.opengl_software_card.setContent(content)

    def _runtime_health_description(self, report: RuntimeHealth) -> str:
        """Return a compact localized capability summary."""
        available = self.tr("Available")
        unavailable = self.tr("Unavailable")
        cpu_status = available if report.cpu.available else unavailable
        cuda_status = available if report.cuda.available else unavailable
        adapter_version = report.adapters_version or self.tr("not installed")
        summary = self.tr(
            "Native helpers: {available}/{total} · nep-adapters: {version} · "
            "CPU: {cpu} · CUDA: {cuda}"
        ).format(
            available=report.native_available_count,
            total=len(report.native),
            version=adapter_version,
            cpu=cpu_status,
            cuda=cuda_status,
        )
        probe = getattr(self, "_opengl_probe", None)
        if probe is not None and not getattr(probe, "is_headless", False):
            if probe.available:
                gl_mode = self.tr("Software") if probe.is_software else self.tr("Hardware")
                gl_detail = probe.version or probe.renderer or gl_mode
                gl_status = (
                    f"{gl_detail} ({gl_mode})"
                    if (probe.version or probe.renderer)
                    else gl_mode
                )
            else:
                gl_status = unavailable
            summary = f"{summary} · OpenGL: {gl_status}"
        return summary

    def _refresh_runtime_health_content(self) -> None:
        """Render the latest runtime capability snapshot on the settings card."""
        self.runtime_health_card.setContent(
            self._runtime_health_description(self._runtime_health)
        )

    def refresh_runtime_health(self) -> None:
        """Recheck native helpers, NEP backends, and OpenGL diagnostics without restarting."""
        self._refresh_opengl_status_content(force_refresh=True)
        self._runtime_health = inspect_runtime_health()
        self._refresh_runtime_health_content()
        if not self._runtime_health.native_complete:
            missing = ", ".join(
                item.name
                for item in self._runtime_health.native
                if not item.available
            )
            MessageManager.send_warning_message(
                self.tr(
                    "Native helpers are incomplete ({missing}). Reinstall the "
                    "NepTrainKit wheel for this Python version."
                ).format(missing=missing)
            )
            return
        if not self._runtime_health.cpu.available:
            MessageManager.send_warning_message(
                self.tr(
                    "The NEP CPU backend is unavailable. Install "
                    "nep-adapters>=1.0.3 and refresh."
                )
            )
            return
        MessageManager.send_info_message(
            self.tr("Runtime check completed.")
        )

    def check_runtime_update(self) -> None:
        """Check and install the currently selected managed runtime."""
        notifier = getattr(self.window(), "auto_update_notifier", None)
        if notifier is not None:
            self._runtime_update_worker = notifier.runtime_update_worker
        elif not hasattr(self, "_runtime_update_worker"):
            self._runtime_update_worker = RuntimePackageUpdateWorker(self, spec=MANAGED_RUNTIME_SPEC)
        self._runtime_update_worker.check(
            on_finished=self._on_runtime_update_finished
        )

    def _on_runtime_update_finished(self, result) -> None:
        if result.get("ok") and result.get("updated"):
            self.runtime_update_card.setContent(
                self.tr(
                    "{package} v{version} is ready; restart NepTrainKit to activate it"
                ).format(
                    package=MANAGED_RUNTIME_SPEC.distribution,
                    version=result.get("version", ""),
                )
            )

    def check_update(self):
        """Trigger the application update workflow for NepTrainKit.

        Returns
        -------
        None
            Starts an asynchronous update check.
        """
        self._update_worker = UpdateWoker(self)
        self._update_worker.check_update(manual=True, on_finished=self._on_update_check_finished)

    def check_update_nep89(self):
        """Check for updates of the bundled NEP89 model assets.

        Returns
        -------
        None
            Starts an asynchronous NEP89 update check.
        """
        self._update_nep89_worker = UpdateNEP89Woker(self)
        self._update_nep89_worker.check_update()

    def _base_about_description(self) -> str:
        """Return the base About card description text."""
        return 'Copyright @' + f" {YEAR}, {AUTHOR}. " + self.tr("Version") + f" {__version__}"

    def _refresh_about_update_content(self) -> None:
        """Refresh the About card text based on cached update status."""
        description = self._base_about_description()
        pending_version = get_pending_update_version()
        if pending_version:
            prefix = self.tr("New version available: v")
            description += f"\n{prefix}{pending_version}"
        if hasattr(self.about_card, "setContent"):
            self.about_card.setContent(description)

    def refresh_update_hint(self) -> None:
        """Public hook used by main window to refresh update hint text."""
        self._refresh_about_update_content()

    def _on_update_check_finished(self, _result) -> None:
        """Refresh local/global update hints after manual check."""
        self._refresh_about_update_content()
        win = self.window()
        if hasattr(win, "refresh_update_indicators"):
            win.refresh_update_indicators()
