"""Console toolbar for creating and executing card instances."""

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QAction
from PySide6.QtWidgets import QApplication, QGridLayout, QSizePolicy, QWidget
from qfluentwidgets import (
    PrimaryPushButton,
    PushButton,
    CommandBar,
    FluentIcon,
    RoundMenu,
    ToolTipFilter,
    ToolTipPosition,
    TransparentToolButton,
)

from NepTrainKit.paths import get_user_config_path, ensure_directory
from NepTrainKit.core import load_cards_from_directory
from NepTrainKit.ui.widgets.card_metadata import CardLibraryPopup

from ase.io import extxyz, cif, vasp  # noqa: F401
from NepTrainKit.ui.views._card import *  # noqa: F401, F403


card_path = ensure_directory(get_user_config_path() / "cards")
load_cards_from_directory(card_path)


class ConsoleWidget(QWidget):
    """Command bar for creating and executing card instances.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget that owns the console.

    Attributes
    ----------
    newCardSignal : Signal
        Emitted with the selected card class name when a menu entry is chosen.
    stopSignal : Signal
        Emitted when the stop action is triggered.
    runSignal : Signal
        Emitted when the run action is triggered.
    """

    newCardSignal = Signal(str)
    viewOutputSignal = Signal()
    viewAllOutputsSignal = Signal()
    stopSignal = Signal()
    runSignal = Signal()
    forceRunSignal = Signal()
    runFromSelectedSignal = Signal()

    def __init__(self, parent=None):
        """Initialize the widget and populate the initial actions."""
        super().__init__(parent)
        self.setObjectName("ConsoleWidget")
        self.setFixedHeight(54)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QWidget#ConsoleWidget {"
            "border: 1px solid rgba(100,120,128,38); border-radius: 10px;"
            "background: rgba(255,255,255,232); }"
        )
        self.init_ui()

    def init_ui(self):
        """Construct layouts, configure menus, and wire up actions."""
        self.gridLayout = QGridLayout(self)
        self.gridLayout.setObjectName("console_gridLayout")
        self.gridLayout.setContentsMargins(6, 3, 6, 3)
        self.setting_command = CommandBar(self)
        self.new_card_button = PrimaryPushButton(
            FluentIcon.ADD,
            self.tr("Add new card"),
            self,
        )
        self.new_card_button.setMaximumWidth(200)
        self.new_card_button.setObjectName("new_card_button")

        self.new_card_button.setToolTip(self.tr("Add a new card"))
        self.new_card_button.installEventFilter(
            ToolTipFilter(self.new_card_button, 300, ToolTipPosition.TOP)
        )
        self.new_card_button.clicked.connect(self.show_card_library)
        self.card_popup: CardLibraryPopup | None = None

        self.view_output_action = QAction(
            QIcon(r":/images/src/images/show_nep.svg"),
            self.tr("View final output"),
            self,
        )
        self.view_output_action.setToolTip(
            self.tr("Open the final workflow output in NEP Dataset Display")
        )
        self.view_output_action.setEnabled(False)
        self.view_output_action.triggered.connect(self.view_output)
        self.view_output_button = self.setting_command.addAction(
            self.view_output_action
        )
        self.view_output_button.setText(self.tr("View final output"))
        self.view_output_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.view_output_button.adjustSize()
        self.view_output_button.setAccessibleName(self.tr("View final output"))

        self.view_all_outputs_action = QAction(
            QIcon(r":/images/src/images/show_nep.svg"),
            self.tr("View all stage outputs"),
            self,
        )
        self.view_all_outputs_action.setToolTip(
            self.tr("Open outputs from all checked stages in NEP Dataset Display")
        )
        self.view_all_outputs_action.setEnabled(False)
        self.view_all_outputs_action.triggered.connect(self.view_all_outputs)

        self.view_output_menu = RoundMenu(parent=self)
        self.view_output_menu.addAction(self.view_output_action)
        self.view_output_menu.addAction(self.view_all_outputs_action)

        self.view_output_menu_button = TransparentToolButton(
            FluentIcon.CHEVRON_DOWN_MED,
            self,
        )
        self.view_output_menu_button.setFixedSize(24, 32)
        self.view_output_menu_button.setIconSize(QSize(11, 11))
        self.view_output_menu_button.setToolTip(self.tr("More view output options"))
        self.view_output_menu_button.setAccessibleName(
            self.tr("More view output options")
        )
        self.view_output_menu_button.setEnabled(False)
        self.view_output_menu_button.installEventFilter(
            ToolTipFilter(self.view_output_menu_button, 300, ToolTipPosition.TOP)
        )
        self.view_output_menu_button.clicked.connect(self._show_view_output_menu)
        self.setting_command.addWidget(self.view_output_menu_button)

        self.run_button = PushButton(
            QIcon(r":/images/src/images/run.svg"),
            self.tr("Run"),
            self,
        )
        self.run_button.setToolTip(
            self.tr("Run selected cards (Shift+Click to force rerun all)")
        )
        self.run_button.setAccessibleName(self.tr("Run selected cards"))
        self.run_button.installEventFilter(
            ToolTipFilter(self.run_button, 300, ToolTipPosition.TOP)
        )
        self.run_button.clicked.connect(self.run)

        self.run_cached_action = QAction(
            QIcon(r":/images/src/images/run.svg"),
            self.tr("Run (reuse cached prefix)"),
            self,
        )
        self.run_cached_action.triggered.connect(self.runSignal.emit)
        self.force_run_action = QAction(
            FluentIcon.SYNC.icon(),
            self.tr("Force rerun all"),
            self,
        )
        self.force_run_action.triggered.connect(self.forceRunSignal.emit)
        self.run_from_selected_action = QAction(
            FluentIcon.PLAY.icon(),
            self.tr("Run from selected card"),
            self,
        )
        self.run_from_selected_action.triggered.connect(
            self.runFromSelectedSignal.emit
        )

        self.run_menu = RoundMenu(parent=self)
        self.run_menu.addAction(self.run_cached_action)
        self.run_menu.addAction(self.run_from_selected_action)
        self.run_menu.addSeparator()
        self.run_menu.addAction(self.force_run_action)

        self.run_menu_button = TransparentToolButton(
            FluentIcon.CHEVRON_DOWN_MED,
            self,
        )
        self.run_menu_button.setFixedSize(24, 32)
        self.run_menu_button.setIconSize(QSize(11, 11))
        self.run_menu_button.setToolTip(self.tr("More run options"))
        self.run_menu_button.setAccessibleName(self.tr("More run options"))
        self.run_menu_button.installEventFilter(
            ToolTipFilter(self.run_menu_button, 300, ToolTipPosition.TOP)
        )
        self.run_menu_button.clicked.connect(self._show_run_menu)

        self.stop_button = PushButton(
            QIcon(r":/images/src/images/stop.svg"),
            self.tr("Stop"),
            self,
        )
        self.stop_button.setToolTip(self.tr("Stop running cards"))
        self.stop_button.setAccessibleName(self.tr("Stop running cards"))
        self.stop_button.installEventFilter(
            ToolTipFilter(self.stop_button, 300, ToolTipPosition.TOP)
        )
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)

        self.gridLayout.addWidget(self.new_card_button, 0, 0, 1, 1)
        self.gridLayout.addWidget(self.setting_command, 0, 1, 1, 1)
        self.gridLayout.addWidget(self.run_button, 0, 2, 1, 1)
        self.gridLayout.addWidget(self.run_menu_button, 0, 3, 1, 1)
        self.gridLayout.addWidget(self.stop_button, 0, 4, 1, 1)
        self.gridLayout.setColumnStretch(1, 1)

    def show_card_library(self):
        """Open the categorized card picker below the Add Card button."""
        if self.card_popup is None:
            self.card_popup = CardLibraryPopup(self)
            self.card_popup.cardRequested.connect(self.newCardSignal.emit)
        self.card_popup.show_for(self.new_card_button)

    def run(self, *args, **kwargs):
        """Emit the run signal (or force-rerun when Shift is held)."""
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.forceRunSignal.emit()
        else:
            self.runSignal.emit()

    def _show_run_menu(self) -> None:
        """Show cached-run, run-from-selected, and force-rerun options."""
        pos = self.run_menu_button.mapToGlobal(
            QPoint(0, self.run_menu_button.height())
        )
        self.run_menu.exec(pos)

    def view_output(self, *args, **kwargs):
        """Request opening the final workflow output."""
        self.viewOutputSignal.emit()

    def view_all_outputs(self, *args, **kwargs):
        """Request opening outputs from all checked workflow stages."""
        self.viewAllOutputsSignal.emit()

    def _show_view_output_menu(self) -> None:
        """Show the secondary dropdown with final and all-stage view scopes."""
        pos = self.view_output_menu_button.mapToGlobal(
            QPoint(0, self.view_output_menu_button.height())
        )
        self.view_output_menu.exec(pos)

    def set_output_available(
        self,
        available: bool,
        *,
        all_available: bool | None = None,
    ) -> None:
        """Keep the output handoff actions aligned with workflow state."""
        final_available = bool(available)
        any_available = final_available if all_available is None else bool(all_available)
        self.view_output_action.setEnabled(final_available)
        self.view_all_outputs_action.setEnabled(any_available)
        self.view_output_menu_button.setEnabled(final_available or any_available)

    def stop(self, *args, **kwargs):
        """Emit the stop signal to abort card execution."""
        self.stopSignal.emit()

    def set_running(self, running: bool) -> None:
        """Enable Stop only while the workflow chain is executing."""
        self.stop_button.setEnabled(bool(running))
