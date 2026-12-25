"""Zero-config AI L1 assistant dialog for prompt packs and workflow import."""

from __future__ import annotations

import copy
import json
from typing import Any

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SpinBox,
    StrongBodyLabel,
)

from NepTrainKit.core import MessageManager
from NepTrainKit.core.ai_prompt_pack import (
    AIPromptPack,
    AIWorkflowPreview,
    build_workflow_prompt_pack,
    preview_ai_workflow_proposal,
)


def _monospace_font() -> QFont:
    font = QFont("Menlo")
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(10)
    return font


def _discover_session_audit_run(parent: Any) -> Any:
    """Walk parent/window owners to find the current session's latest AuditResult."""
    visited: set[int] = set()
    queue: list[Any] = [parent]
    while queue:
        current = queue.pop(0)
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        audited = getattr(current, "_audited_result", None)
        if audited is not None:
            return audited
        for attr in ("_parent", "_menu_owner"):
            owner = getattr(current, attr, None)
            if owner is not None and id(owner) not in visited:
                queue.append(owner)
        parent_fn = getattr(current, "parentWidget", None)
        if callable(parent_fn):
            try:
                owner = parent_fn()
            except RuntimeError:
                owner = None
            if owner is not None and id(owner) not in visited:
                queue.append(owner)
        window_fn = getattr(current, "window", None)
        if callable(window_fn):
            try:
                win = window_fn()
            except RuntimeError:
                win = None
            if win is not None and id(win) not in visited:
                queue.append(win)
    return None


class AIPromptPackDialog(QDialog):
    """Modal dialog for AI L1 prompt generation and validated workflow import.

    Tab 1 builds a privacy-redacted prompt pack (optionally including a
    redacted Training Set Audit summary) that users can copy into any web AI
    chat without API keys.

    Tab 2 extracts, strictly validates, and estimates the output scale of an
    AI reply before enabling transactional import into Make Dataset.
    """

    workflowImportRequested = Signal(dict, bool)
    workflowValidated = Signal(dict)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        audit_run: Any = None,
        audit_summary: dict[str, Any] | None = None,
        input_count: int = 1,
        allow_direct_import: bool = True,
        default_replace: bool = False,
        initial_tab: int = 0,
    ) -> None:
        super().__init__(parent)
        self._explicit_audit_run = audit_run
        self._session_audit_run = (
            _discover_session_audit_run(parent)
            if audit_run is None and audit_summary is None
            else None
        )
        self._audit_run = (
            audit_run if audit_run is not None else self._session_audit_run
        )
        self._audit_summary = copy.deepcopy(audit_summary) if audit_summary is not None else None
        self._allow_direct_import = bool(allow_direct_import)
        self._default_replace = bool(default_replace)
        self._current_pack: AIPromptPack | None = None
        self._current_preview: AIWorkflowPreview | None = None
        self.imported_workflow: dict[str, Any] | None = None
        self.replace_existing: bool = self._default_replace

        self.setObjectName("AIPromptPackDialog")
        self.setWindowTitle(self.tr("AI Workflow Assistant (L1)"))
        self.resize(880, 680)
        self.setMinimumSize(720, 560)

        self._build_ui(max(1, int(input_count)))
        self._apply_styles()
        self.refresh_prompt_pack()

        if 0 <= int(initial_tab) < self.tabs.count():
            self.tabs.setCurrentIndex(int(initial_tab))

    def _build_ui(self, input_count: int) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        title_label = StrongBodyLabel(self.tr("AI Workflow Assistant (Zero-Config L1)"), self)
        subtitle_label = CaptionLabel(
            self.tr(
                "Generate a privacy-redacted prompt pack for any web AI chat, then validate and preview the returned workflow before importing."
            ),
            self,
        )
        subtitle_label.setWordWrap(True)
        root.addWidget(title_label)
        root.addWidget(subtitle_label)

        self.tabs = QTabWidget(self)
        self.tabs.setObjectName("aiAssistantTabs")
        self.tabs.setDocumentMode(True)

        self.prompt_tab = self._build_prompt_tab()
        self.import_tab = self._build_import_tab(input_count)
        self.tabs.addTab(self.prompt_tab, self.tr("Generate Prompt Pack"))
        self.tabs.addTab(self.import_tab, self.tr("Validate & Import AI Reply"))
        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.addStretch(1)
        self.close_button = PushButton(self.tr("Close"), self)
        self.close_button.clicked.connect(self.reject)
        footer.addWidget(self.close_button)
        root.addLayout(footer)

    def _build_prompt_tab(self) -> QWidget:
        tab = QWidget(self.tabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 10, 6, 6)
        layout.setSpacing(10)

        self.privacy_badge_frame = QFrame(tab)
        self.privacy_badge_frame.setObjectName("aiPrivacyBadge")
        badge_layout = QHBoxLayout(self.privacy_badge_frame)
        badge_layout.setContentsMargins(12, 8, 12, 8)
        badge_layout.setSpacing(8)
        self.privacy_badge_label = QLabel("", self.privacy_badge_frame)
        self.privacy_badge_label.setObjectName("aiPrivacyBadgeText")
        self.privacy_badge_label.setWordWrap(True)
        badge_layout.addWidget(self.privacy_badge_label, 1)
        self.attach_session_audit_checkbox = CheckBox(
            self.tr("Attach current Training Set Audit summary"),
            self.privacy_badge_frame,
        )
        self.attach_session_audit_checkbox.setChecked(
            self._session_audit_run is not None
        )
        self.attach_session_audit_checkbox.setVisible(
            self._explicit_audit_run is None
            and self._audit_summary is None
            and self._session_audit_run is not None
        )
        self.attach_session_audit_checkbox.toggled.connect(
            self._on_attach_session_audit_toggled
        )
        badge_layout.addWidget(self.attach_session_audit_checkbox)
        layout.addWidget(self.privacy_badge_frame)

        form_grid = QGridLayout()
        form_grid.setContentsMargins(0, 0, 0, 0)
        form_grid.setHorizontalSpacing(10)
        form_grid.setVerticalSpacing(8)

        goal_label = BodyLabel(self.tr("Workflow goal (optional)"), tab)
        self.goal_edit = LineEdit(tab)
        self.goal_edit.setClearButtonEnabled(True)
        self.goal_edit.setPlaceholderText(
            self.tr("Describe target chemistry, defects, spin states, or dataset gaps...")
        )
        self.goal_edit.textChanged.connect(self.refresh_prompt_pack)
        form_grid.addWidget(goal_label, 0, 0)
        form_grid.addWidget(self.goal_edit, 0, 1, 1, 5)

        budget_label = BodyLabel(self.tr("Structure budget (optional)"), tab)
        self.budget_spin = SpinBox(tab)
        self.budget_spin.setRange(0, 50000)
        self.budget_spin.setSingleStep(50)
        self.budget_spin.setSpecialValueText(self.tr("Auto"))
        self.budget_spin.setValue(0)
        self.budget_spin.valueChanged.connect(self.refresh_prompt_pack)

        seed_label = BodyLabel(self.tr("Seed hint (optional)"), tab)
        self.seed_hint_edit = LineEdit(tab)
        self.seed_hint_edit.setClearButtonEnabled(True)
        self.seed_hint_edit.setPlaceholderText(
            self.tr("e.g. 2-atom Si diamond cell or FeNi FCC cell")
        )
        self.seed_hint_edit.textChanged.connect(self.refresh_prompt_pack)

        lang_label = BodyLabel(self.tr("Prompt language"), tab)
        self.language_combo = ComboBox(tab)
        self.language_combo.addItem(self.tr("Chinese"), userData="zh")
        self.language_combo.addItem(self.tr("English"), userData="en")
        default_lang = "zh" if QLocale().language() == QLocale.Language.Chinese else "en"
        lang_idx = self.language_combo.findData(default_lang)
        if lang_idx >= 0:
            self.language_combo.setCurrentIndex(lang_idx)
        self.language_combo.currentIndexChanged.connect(self.refresh_prompt_pack)

        form_grid.addWidget(budget_label, 1, 0)
        form_grid.addWidget(self.budget_spin, 1, 1)
        form_grid.addWidget(seed_label, 1, 2)
        form_grid.addWidget(self.seed_hint_edit, 1, 3)
        form_grid.addWidget(lang_label, 1, 4)
        form_grid.addWidget(self.language_combo, 1, 5)
        form_grid.setColumnStretch(3, 1)
        layout.addLayout(form_grid)

        focus_row = QHBoxLayout()
        focus_row.setContentsMargins(0, 0, 0, 0)
        focus_row.setSpacing(12)
        focus_label = BodyLabel(self.tr("Card focus areas"), tab)
        focus_row.addWidget(focus_label)
        self.focus_checkboxes: dict[str, CheckBox] = {}
        for key, label in (
            ("lattice", self.tr("Lattice")),
            ("defect", self.tr("Defect")),
            ("alloy", self.tr("Alloy")),
            ("magnetism", self.tr("Magnetism")),
            ("solvation", self.tr("Solvation")),
            ("filter", self.tr("Filter")),
        ):
            box = CheckBox(label, tab)
            box.toggled.connect(self.refresh_prompt_pack)
            self.focus_checkboxes[key] = box
            focus_row.addWidget(box)
        focus_row.addStretch(1)
        layout.addLayout(focus_row)

        self.selected_cards_label = CaptionLabel("", tab)
        self.selected_cards_label.setWordWrap(True)
        layout.addWidget(self.selected_cards_label)

        self.prompt_preview = QPlainTextEdit(tab)
        self.prompt_preview.setObjectName("aiPromptPreview")
        self.prompt_preview.setReadOnly(True)
        self.prompt_preview.setFont(_monospace_font())
        layout.addWidget(self.prompt_preview, 1)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(10)
        self.prompt_guidance_label = CaptionLabel(
            self.tr(
                "Copy and paste this prompt into any web AI chat, then switch to the next tab to validate and import the reply."
            ),
            tab,
        )
        self.prompt_guidance_label.setWordWrap(True)
        self.copy_prompt_button = PrimaryPushButton(
            FluentIcon.COPY,
            self.tr("Copy Prompt"),
            tab,
        )
        self.copy_prompt_button.clicked.connect(self.copy_prompt_to_clipboard)
        action_row.addWidget(self.prompt_guidance_label, 1)
        action_row.addWidget(self.copy_prompt_button)
        layout.addLayout(action_row)
        return tab

    def _build_import_tab(self, input_count: int) -> QWidget:
        tab = QWidget(self.tabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 10, 6, 6)
        layout.setSpacing(10)

        input_header = QHBoxLayout()
        input_header.setContentsMargins(0, 0, 0, 0)
        input_header.setSpacing(8)
        reply_label = BodyLabel(
            self.tr("Paste the full AI reply (Markdown prose and JSON code blocks are supported)"),
            tab,
        )
        self.paste_reply_button = PushButton(
            FluentIcon.PASTE,
            self.tr("Paste from Clipboard"),
            tab,
        )
        self.paste_reply_button.clicked.connect(self.paste_reply_from_clipboard)
        self.clear_reply_button = PushButton(
            FluentIcon.DELETE,
            self.tr("Clear"),
            tab,
        )
        self.clear_reply_button.clicked.connect(self._clear_reply)
        input_header.addWidget(reply_label, 1)
        input_header.addWidget(self.paste_reply_button)
        input_header.addWidget(self.clear_reply_button)
        layout.addLayout(input_header)

        self.reply_input = QPlainTextEdit(tab)
        self.reply_input.setObjectName("aiReplyInput")
        self.reply_input.setFont(_monospace_font())
        self.reply_input.setPlaceholderText(
            self.tr("Paste the AI response containing a workflow_schema: 2 JSON block here...")
        )
        self.reply_input.textChanged.connect(self._invalidate_preview)
        layout.addWidget(self.reply_input, 2)

        validate_row = QHBoxLayout()
        validate_row.setContentsMargins(0, 0, 0, 0)
        validate_row.setSpacing(10)
        self.validate_button = PrimaryPushButton(
            FluentIcon.ACCEPT,
            self.tr("Validate & Preview"),
            tab,
        )
        self.validate_button.clicked.connect(self.validate_reply)

        input_count_label = BodyLabel(self.tr("Estimated input structures"), tab)
        self.input_count_spin = SpinBox(tab)
        self.input_count_spin.setRange(1, 100000)
        self.input_count_spin.setValue(input_count)
        self.input_count_spin.valueChanged.connect(self._on_input_count_changed)

        self.validation_status_label = QLabel(self.tr("Not validated yet"), tab)
        self.validation_status_label.setObjectName("aiValidationStatus")
        self.validation_status_label.setWordWrap(True)

        validate_row.addWidget(self.validate_button)
        validate_row.addWidget(input_count_label)
        validate_row.addWidget(self.input_count_spin)
        validate_row.addWidget(self.validation_status_label, 1)
        layout.addLayout(validate_row)

        self.preview_output = QPlainTextEdit(tab)
        self.preview_output.setObjectName("aiPreviewOutput")
        self.preview_output.setReadOnly(True)
        self.preview_output.setFont(_monospace_font())
        self.preview_output.setPlaceholderText(
            self.tr("Validation status, planned stages, estimated output scale, and safety warnings will appear here.")
        )
        layout.addWidget(self.preview_output, 2)

        import_row = QHBoxLayout()
        import_row.setContentsMargins(0, 0, 0, 0)
        import_row.setSpacing(10)

        self.replace_existing_checkbox = CheckBox(
            self.tr("Replace existing workspace cards"),
            tab,
        )
        self.replace_existing_checkbox.setChecked(self._default_replace)
        self.replace_existing_checkbox.setVisible(self._allow_direct_import)

        self.handoff_hint_label = CaptionLabel(
            self.tr(
                "Copy the validated workflow JSON and paste it in Make Dataset (Ctrl+V) or import it via AI Assistant (L1)."
            ),
            tab,
        )
        self.handoff_hint_label.setWordWrap(True)
        self.handoff_hint_label.setVisible(not self._allow_direct_import)

        self.copy_validated_json_button = PushButton(
            FluentIcon.COPY,
            self.tr("Copy Validated Workflow JSON"),
            tab,
        )
        self.copy_validated_json_button.setEnabled(False)
        self.copy_validated_json_button.clicked.connect(self.copy_validated_json)

        self.import_button = PrimaryPushButton(
            FluentIcon.DOWNLOAD,
            self.tr("Import to Make Dataset"),
            tab,
        )
        self.import_button.setEnabled(False)
        self.import_button.setVisible(self._allow_direct_import)
        self.import_button.clicked.connect(self._import_validated_workflow)

        import_row.addWidget(self.replace_existing_checkbox)
        import_row.addWidget(self.handoff_hint_label, 1)
        if self._allow_direct_import:
            import_row.addStretch(1)
        import_row.addWidget(self.copy_validated_json_button)
        import_row.addWidget(self.import_button)
        layout.addLayout(import_row)
        return tab

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QFrame#aiPrivacyBadge {
                background: #eaf6f5;
                border: 1px solid #b8dfdc;
                border-radius: 8px;
            }
            QLabel#aiPrivacyBadgeText {
                color: #0b5d5a;
                font-weight: 600;
            }
            QPlainTextEdit#aiPromptPreview,
            QPlainTextEdit#aiReplyInput,
            QPlainTextEdit#aiPreviewOutput {
                border: 1px solid rgba(100, 120, 128, 70);
                border-radius: 8px;
                padding: 6px;
                background: #ffffff;
            }
            QLabel#aiValidationStatus {
                font-weight: 600;
                padding: 2px 6px;
            }
            """
        )

    @property
    def current_prompt_pack(self) -> AIPromptPack | None:
        return self._current_pack

    @property
    def current_preview(self) -> AIWorkflowPreview | None:
        return self._current_preview

    def selected_focus_groups(self) -> list[str]:
        return [key for key, box in self.focus_checkboxes.items() if box.isChecked()]

    def _on_attach_session_audit_toggled(self, checked: bool) -> None:
        if self._explicit_audit_run is None and self._audit_summary is None:
            self._audit_run = self._session_audit_run if checked else None
        self.refresh_prompt_pack()

    def refresh_prompt_pack(self, *_args) -> AIPromptPack:
        budget_val = int(self.budget_spin.value())
        language = str(self.language_combo.currentData() or "zh")
        pack = build_workflow_prompt_pack(
            goal=self.goal_edit.text(),
            audit_run=self._audit_run,
            audit_summary=None if self._audit_run is not None else self._audit_summary,
            focus_groups=self.selected_focus_groups() or None,
            seed_hint=self.seed_hint_edit.text(),
            budget=budget_val if budget_val > 0 else None,
            language=language,
        )
        self._current_pack = pack
        self.prompt_preview.setPlainText(pack.prompt_text)

        if pack.included_audit_summary is not None:
            overview = pack.included_audit_summary.get("overview", {})
            count = int(overview.get("structure_count", 0) or 0)
            elements = ", ".join(overview.get("elements") or ()) or "-"
            self.privacy_badge_label.setText(
                self.tr(
                    "Privacy redacted: paths, project names, and coordinates stripped · Audit summary attached ({count} structures, elements: {elements})"
                ).format(count=count, elements=elements)
            )
        else:
            self.privacy_badge_label.setText(
                self.tr(
                    "Privacy redacted: local paths, project names, and atomic coordinates are never included · No Audit summary attached"
                )
            )

        self.selected_cards_label.setText(
            self.tr("Selected cards ({count}): {cards}").format(
                count=len(pack.selected_cards),
                cards=", ".join(pack.selected_cards),
            )
        )
        return pack

    def copy_prompt_to_clipboard(self) -> None:
        pack = self._current_pack or self.refresh_prompt_pack()
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(pack.prompt_text)
        MessageManager.send_success_message(
            self.tr("Prompt pack copied to clipboard.")
        )

    def paste_reply_from_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        text = clipboard.text() if clipboard is not None else ""
        if not text.strip():
            MessageManager.send_info_message(
                self.tr("Clipboard is empty.")
            )
            return
        self.reply_input.setPlainText(text)
        self.validate_reply()

    def _clear_reply(self) -> None:
        self.reply_input.clear()
        self._invalidate_preview()

    def _invalidate_preview(self) -> None:
        self._current_preview = None
        self.import_button.setEnabled(False)
        self.copy_validated_json_button.setEnabled(False)
        self.validation_status_label.setText(self.tr("Not validated yet"))
        self.validation_status_label.setStyleSheet("color: #526267; font-weight: 600;")
        self.preview_output.clear()

    def _on_input_count_changed(self, _value: int) -> None:
        if self._current_preview is not None:
            self.validate_reply()

    def validate_reply(self) -> AIWorkflowPreview:
        raw_text = self.reply_input.toPlainText()
        preview = preview_ai_workflow_proposal(
            raw_text,
            input_count=int(self.input_count_spin.value()),
        )
        self._current_preview = preview
        self.preview_output.setPlainText(preview.preview_text)

        if not preview.valid:
            self.import_button.setEnabled(False)
            self.copy_validated_json_button.setEnabled(False)
            self.validation_status_label.setText(
                self.tr("Validation failed ({count} error(s))").format(
                    count=len(preview.errors)
                )
            )
            self.validation_status_label.setStyleSheet("color: #a61b1b; font-weight: 600;")
            return preview

        assert preview.scale_estimate is not None
        assert preview.normalized_document is not None
        scale = preview.scale_estimate
        if scale.final_min == scale.final_max:
            scale_str = f"{scale.final_max:,}"
        else:
            scale_str = f"{scale.final_min:,}..{scale.final_max:,}"

        risk = scale.risk_level.upper()
        if scale.risk_level in {"high", "blocked"}:
            self.validation_status_label.setText(
                self.tr(
                    "Valid with scale alert · Risk: {risk} · Peak: {peak:,} · Final: {scale}"
                ).format(risk=risk, peak=scale.peak_max, scale=scale_str)
            )
            color = "#a61b1b" if scale.risk_level == "blocked" else "#b36b00"
        else:
            self.validation_status_label.setText(
                self.tr("Validation passed · Risk: {risk} · Est. outputs: {scale}").format(
                    risk=risk,
                    scale=scale_str,
                )
            )
            color = "#0b6e4f"
        self.validation_status_label.setStyleSheet(f"color: {color}; font-weight: 600;")

        self.copy_validated_json_button.setEnabled(True)
        self.import_button.setEnabled(self._allow_direct_import)
        self.workflowValidated.emit(copy.deepcopy(preview.normalized_document))
        return preview

    def copy_validated_json(self) -> None:
        if self._current_preview is None or not self._current_preview.valid:
            return
        doc = self._current_preview.normalized_document
        if doc is None:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(json.dumps(doc, indent=2, ensure_ascii=False))
        MessageManager.send_success_message(
            self.tr("Validated workflow JSON copied to clipboard.")
        )

    def _import_validated_workflow(self) -> None:
        if not self._allow_direct_import:
            return
        if self._current_preview is None or not self._current_preview.valid:
            return
        doc = self._current_preview.normalized_document
        if doc is None:
            return
        replace = bool(self.replace_existing_checkbox.isChecked())
        self.imported_workflow = copy.deepcopy(doc)
        self.replace_existing = replace
        self.workflowImportRequested.emit(copy.deepcopy(doc), replace)
        self.accept()


__all__ = ["AIPromptPackDialog"]
