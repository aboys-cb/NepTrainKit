#!/usr/bin/env python
# -*- coding: utf-8 -*-
import importlib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication, QTranslator, Qt
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QFrame,
    QHeaderView,
    QLabel,
)
from qfluentwidgets import ComboBox, ListWidget, PrimaryPushButton, PushButton, TableWidget

from NepTrainKit.core.audit.result import (
    AuditBiasType,
    AuditDimension,
    AuditFindingKind,
    AuditResult,
    AuditSeverity,
    AuditSlice,
    AuditStatus,
    CompositionPhaseEvidence,
    CompositionMagneticEvidence,
    CompositionPoint,
    DatasetInventory,
    ElementMagneticEvidence,
    ElementPairMagneticEvidence,
    PhaseInventory,
    MagneticInventory,
    StructureMagneticEvidence,
    StructurePhaseEvidence,
)
from NepTrainKit.ui import pages as ui_pages
from NepTrainKit.ui.pages import training_set_audit
from NepTrainKit.ui.pages.training_set_audit import TrainingSetAuditWidget
from NepTrainKit.ui.widgets.audit_chart import AuditChartWidget


class TestTrainingSetAuditWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    @staticmethod
    def _histogram(plot_id, title):
        return {
            "kind": "histogram",
            "id": plot_id,
            "title": title,
            "x_label": "Value",
            "y_label": "Structures",
            "series": (
                {
                    "counts": (1, 2),
                    "bin_edges": (0.0, 0.5, 1.0),
                    "bin_labels": ("0-50%", "50-100%"),
                    "highlighted_bins": (0,),
                    "structure_indices": ((0,), (1, 2)),
                },
            ),
        }

    def _dashboard_result(self):
        return AuditResult(
            dataset_id="train.xyz",
            generated_at="2026-07-10T08:30:00+00:00",
            inputs={"structure_count": 3},
            dimensions=(
                AuditDimension(
                    "composition",
                    "Composition",
                    AuditStatus.AVAILABLE,
                    plots=(
                        self._histogram("composition:Fe", "Fe concentration"),
                        self._histogram("composition:O", "O concentration"),
                    ),
                ),
                AuditDimension(
                    "label_ranges",
                    "Label ranges",
                    AuditStatus.PARTIAL,
                    "Available on labeled subsets only: force (2/3).",
                    plots=(self._histogram("label_ranges:max_force", "Maximum force"),),
                ),
                AuditDimension(
                    "data_quality",
                    "Data quality",
                    AuditStatus.AVAILABLE,
                    plots=(
                        self._histogram(
                            "data_quality:pair_r_min_hist",
                            "Minimum pair distance",
                        ),
                    ),
                ),
            ),
            slices=(
                AuditSlice(
                    id="data_quality:short_distance",
                    title="Overlapping atoms",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.BLOCKER,
                    structure_indices=(0,),
                    observed="One structure contains an atom pair closer than 0.5 Å.",
                    interpretation="This is a conservative collision signal.",
                    limit="Specialized collision datasets may intentionally contain very short distances.",
                ),
                AuditSlice(
                    id="data_quality:net_force_imbalance",
                    title="Non-zero net force (momentum drift)",
                    dimension_id="data_quality",
                    severity=AuditSeverity.MEDIUM,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.REVIEW,
                    structure_indices=(1, 2),
                    observed="Two structures have a net force magnitude |ΣF| above 0.05 eV/Å.",
                    interpretation="Inspect DFT force convergence.",
                    limit="Verify SCF convergence before training.",
                ),
            ),
            overview_metrics={
                "structures": 3,
                "finding_count": 2,
                "severity_counts": {"high": 1, "medium": 1},
                "composition": {"sparse_bin_count": 1},
                "label_ranges": {
                    "energy_labeled_count": 3,
                    "force_labeled_count": 2,
                    "virial_labeled_count": 0,
                    "label_total_count": 3,
                },
                "label_counts": {"energy": 3, "force": 2, "virial": 0},
            },
            inventory=DatasetInventory(
                structure_count=3,
                elements=("Fe", "Ni"),
                composition_points=(
                    CompositionPoint(
                        reduced_counts=(1, 0),
                        fractions=(1.0, 0.0),
                        structure_count=1,
                        share=1 / 3,
                        structure_indices=(0,),
                        atom_counts=((16, 1),),
                    ),
                    CompositionPoint(
                        reduced_counts=(1, 1),
                        fractions=(0.5, 0.5),
                        structure_count=2,
                        share=2 / 3,
                        structure_indices=(1, 2),
                        atom_counts=((16, 2),),
                    ),
                ),
                atom_counts=((16, 3),),
            ),
        )

    @staticmethod
    def _magnetic_structure(index: int, label: str, net: float, q_peak: float):
        return StructureMagneticEvidence(
            source_index=index,
            atom_count=16,
            spin_atom_count=16,
            order_label=label,
            confidence_state="strong",
            mean_moment=1.5,
            moment_std=0.1,
            net_moment_ratio=net,
            collinearity=1.0 if label in {"fm", "afm"} else 0.4,
            coplanarity=1.0,
            neighbor_correlation=1.0 if label == "fm" else -0.5,
            neighbor_abs_correlation=1.0,
            parallel_fraction=1.0 if label == "fm" else 0.0,
            antiparallel_fraction=0.0 if label == "fm" else 0.5,
            q_peak_strength=q_peak,
            q_vector=(1, 0, 0) if q_peak else (0, 0, 0),
        )

    def test_magnetic_order_map_evidence_and_filter_are_available_together(self):
        base = self._dashboard_result()
        magnetic = MagneticInventory(
            schema_version="magnetic-inventory-v1",
            method_id="spin-order-sf-neighbor-v1",
            analysis_strategy="all-spin-structures-v1",
            source_structure_count=3,
            analyzed_structure_count=3,
            missing_spin_count=0,
            composition_points=(
                CompositionMagneticEvidence(
                    reduced_counts=(1, 0), source_structure_count=1,
                    analyzed_structure_count=1, missing_spin_count=0,
                    order_fractions=(("fm", 1.0),),
                    confidence_counts=(("strong", 1),),
                    mean_net_moment_ratio=1.0, mean_collinearity=1.0,
                    mean_q_peak_strength=0.0,
                    structures=(self._magnetic_structure(0, "fm", 1.0, 0.0),),
                ),
                CompositionMagneticEvidence(
                    reduced_counts=(1, 1), source_structure_count=2,
                    analyzed_structure_count=2, missing_spin_count=0,
                    order_fractions=(("afm", 0.5), ("pm_like", 0.5)),
                    confidence_counts=(("strong", 2),),
                    mean_net_moment_ratio=0.05, mean_collinearity=0.7,
                    mean_q_peak_strength=0.55,
                    structures=(
                        self._magnetic_structure(1, "afm", 0.0, 1.0),
                        self._magnetic_structure(2, "pm_like", 0.1, 0.1),
                    ),
                ),
            ),
        )
        result = replace(
            base,
            magnetic_inventory=magnetic,
            overview_metrics={
                **base.overview_metrics,
                "magnetic_inventory": {"available": True, "status": "complete"},
            },
        )
        widget = TrainingSetAuditWidget()
        selected = []
        widget.selectStructuresSignal.connect(selected.append)

        widget.set_result(result)

        self.assertEqual(widget.composition_chart.plot_id, "inventory:composition:Ni")
        self.assertTrue(widget.composition_phase_summary_label.isHidden())
        self.assertEqual(widget.analyze_structure_evidence_button.text(), "Analyze remaining")
        magnetic_view = widget.composition_view_selector.findData("magnetic")
        self.assertGreaterEqual(magnetic_view, 0)
        widget.composition_view_selector.setCurrentIndex(magnetic_view)
        self.assertEqual(
            widget.composition_chart.plot_id,
            "inventory:composition-magnetism:Ni",
        )
        self.assertEqual(widget.composition_chart._plot["counts"], (1.0, 2.0))
        self.assertIn("Bar height is the sample count", widget.composition_phase_summary_label.text())
        magnetic_row = next(
            row for row in range(widget.dimension_list.count())
            if widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "magnetic_evidence"
        )
        widget.dimension_list.setCurrentRow(magnetic_row)
        self.assertEqual(widget.plot_selector.count(), 1)
        self.assertEqual(
            widget._active_plots[0]["id"], "magnetic_evidence:overall"
        )
        self.assertEqual(
            widget._active_plots[0]["kind"], "category_share_stacks"
        )
        afm_index = widget.composition_magnetic_selector.findData("afm")
        widget.composition_magnetic_selector.setCurrentIndex(afm_index)
        widget._emit_composition_structures()
        self.assertEqual(selected[-1], [1])

    def test_magnetic_evidence_crosses_structure_phase_and_element_local_patterns(self):
        base = self._dashboard_result()
        magnetic_structures = (
            replace(
                self._magnetic_structure(0, "fm", 1.0, 0.0),
                element_evidence=(ElementMagneticEvidence(
                    element="Fe", atom_count=16, spin_atom_count=16,
                    order_label="aligned", mean_moment=2.1,
                    net_moment_ratio=1.0, collinearity=1.0,
                    intra_element_correlation=1.0, intra_element_pair_count=192,
                    q_peak_strength=0.0, q_vector=(0, 0, 0),
                ),),
            ),
            replace(
                self._magnetic_structure(1, "afm", 0.0, 1.0),
                order_subtype="double_layered",
                element_evidence=(
                    ElementMagneticEvidence(
                        element="Fe", atom_count=8, spin_atom_count=8,
                        order_label="compensated", mean_moment=2.0,
                        net_moment_ratio=0.0, collinearity=1.0,
                        intra_element_correlation=-1.0, intra_element_pair_count=48,
                        q_peak_strength=1.0, q_vector=(1, 0, 0),
                    ),
                    ElementMagneticEvidence(
                        element="Ni", atom_count=8, spin_atom_count=8,
                        order_label="aligned", mean_moment=0.6,
                        net_moment_ratio=1.0, collinearity=1.0,
                        intra_element_correlation=1.0, intra_element_pair_count=48,
                        q_peak_strength=0.0, q_vector=(0, 0, 0),
                    ),
                ),
                element_pair_evidence=(ElementPairMagneticEvidence(
                    element_a="Fe", element_b="Ni", pair_count=96,
                    correlation=-1.0, coupling_label="antiparallel",
                ),),
            ),
            replace(
                self._magnetic_structure(2, "pm_like", 0.1, 0.1),
                element_evidence=(
                    ElementMagneticEvidence(
                        element="Fe", atom_count=8, spin_atom_count=8,
                        order_label="compensated", mean_moment=2.0,
                        net_moment_ratio=0.1, collinearity=1.0,
                        intra_element_correlation=-0.8, intra_element_pair_count=48,
                        q_peak_strength=0.8, q_vector=(1, 0, 0),
                    ),
                    ElementMagneticEvidence(
                        element="Ni", atom_count=8, spin_atom_count=8,
                        order_label="aligned", mean_moment=0.6,
                        net_moment_ratio=0.9, collinearity=1.0,
                        intra_element_correlation=0.9, intra_element_pair_count=48,
                        q_peak_strength=0.1, q_vector=(1, 0, 0),
                    ),
                ),
                element_pair_evidence=(ElementPairMagneticEvidence(
                    element_a="Fe", element_b="Ni", pair_count=96,
                    correlation=0.0, coupling_label="mixed",
                ),),
            ),
        )
        magnetic = MagneticInventory(
            schema_version="magnetic-inventory-v3",
            method_id="spin-order-layer-afm-v3",
            analysis_strategy="all-spin-structures-v1",
            source_structure_count=3, analyzed_structure_count=2,
            missing_spin_count=1,
            composition_points=(
                CompositionMagneticEvidence(
                    reduced_counts=(1, 0), source_structure_count=1,
                    analyzed_structure_count=1, missing_spin_count=0,
                    order_fractions=(("fm", 1.0),), confidence_counts=(("strong", 1),),
                    mean_net_moment_ratio=1.0, mean_collinearity=1.0,
                    mean_q_peak_strength=0.0, structures=(magnetic_structures[0],),
                ),
                CompositionMagneticEvidence(
                    reduced_counts=(1, 1), source_structure_count=2,
                    analyzed_structure_count=1, missing_spin_count=1,
                    order_fractions=(("afm", 1.0),),
                    confidence_counts=(("strong", 1),),
                    mean_net_moment_ratio=0.0, mean_collinearity=1.0,
                    mean_q_peak_strength=1.0, structures=(magnetic_structures[1],),
                ),
            ),
        )
        phase = PhaseInventory(
            schema_version="phase-inventory-v2", method_id="adaptive-cna-ordering-v1",
            reference_bank_id="aflow-l12-laves-v1", analysis_strategy="all-structures-v1",
            source_structure_count=3, analyzed_structure_count=3, analyzed_atom_count=48,
            composition_points=(
                CompositionPhaseEvidence(
                    reduced_counts=(1, 0), source_structure_count=1,
                    analyzed_structure_count=1, analyzed_atom_count=16,
                    local_phase_fractions=(("fcc", 1.0),),
                    structure_phase_fractions=(("fcc", 1.0),),
                    confidence_counts=(("strong", 1),),
                    structures=(StructurePhaseEvidence(
                        source_index=0, atom_count=16, phase_label="fcc",
                        confidence_state="strong", local_phase_fractions=(("fcc", 1.0),),
                    ),),
                ),
                CompositionPhaseEvidence(
                    reduced_counts=(1, 1), source_structure_count=2,
                    analyzed_structure_count=2, analyzed_atom_count=32,
                    local_phase_fractions=(("fcc", 0.5), ("bcc", 0.5)),
                    structure_phase_fractions=(("fcc", 0.5), ("bcc", 0.5)),
                    confidence_counts=(("strong", 2),),
                    structures=(
                        StructurePhaseEvidence(
                            source_index=1, atom_count=16, phase_label="fcc",
                            confidence_state="strong", local_phase_fractions=(("fcc", 1.0),),
                        ),
                        StructurePhaseEvidence(
                            source_index=2, atom_count=16, phase_label="bcc",
                            confidence_state="strong", local_phase_fractions=(("bcc", 1.0),),
                        ),
                    ),
                ),
            ),
        )
        widget = TrainingSetAuditWidget()
        widget.set_result(replace(base, magnetic_inventory=magnetic, phase_inventory=phase))

        magnetic_row = next(
            row for row in range(widget.dimension_list.count())
            if widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "magnetic_evidence"
        )
        widget.dimension_list.setCurrentRow(magnetic_row)

        plot_ids = {plot["id"] for plot in widget._active_plots}
        self.assertEqual(
            plot_ids,
            {
                "magnetic_evidence:phase_to_order",
                "magnetic_evidence:order_to_phase",
                "magnetic_evidence:overall",
            },
        )
        widget._render_phase_summary()
        self.assertIn("Element-local spin patterns", widget.composition_phase_summary_label.text())
        self.assertIn("Fe", widget.composition_phase_summary_label.text())
        self.assertIn("Ni", widget.composition_phase_summary_label.text())
        phase_to_order = next(
            plot for plot in widget._active_plots
            if plot["id"] == "magnetic_evidence:phase_to_order"
        )
        self.assertEqual(phase_to_order["kind"], "category_share_stacks")
        double_layered = next(
            series
            for series in phase_to_order["series"]
            if series["id"] == "afm_double_layered"
        )
        self.assertEqual(double_layered["structure_indices"][0], (1,))
        no_spin = next(
            series
            for series in phase_to_order["series"]
            if series["id"] == "no_spin"
        )
        self.assertEqual(no_spin["structure_indices"][1], (2,))
        order_to_phase = next(
            plot for plot in widget._active_plots
            if plot["id"] == "magnetic_evidence:order_to_phase"
        )
        no_spin_row = order_to_phase["row_ids"].index("no_spin")
        bcc = next(
            series for series in order_to_phase["series"] if series["id"] == "bcc"
        )
        self.assertEqual(bcc["structure_indices"][no_spin_row], (2,))

    @staticmethod
    def _local_chemistry_plot(scope, center_element, metric_kind):
        scope_title = {
            "angular": "Angular core",
            "radial": "Radial context",
        }[scope]
        if metric_kind == "neighbor_count":
            metric_id = "neighbor_count"
            metric_label = "neighbor count"
        else:
            metric_id = f"neighbor_fraction_{center_element}"
            metric_label = f"{center_element} neighbor fraction"
        return {
            "kind": "histogram",
            "id": f"local_chemistry:{scope}:{center_element}:{metric_id}",
            "scope": scope,
            "center_element": center_element,
            "metric_kind": metric_kind,
            "title": f"{scope_title}: {center_element} {metric_label}",
            "x_label": metric_label.capitalize(),
            "y_label": "Local environments",
            "series": (
                {
                    "id": metric_id,
                    "label": metric_label,
                    "counts": (1, 2),
                    "bin_edges": (0.0, 0.5, 1.0),
                    "structure_indices": ((4,), (11,)),
                },
            ),
        }

    def _local_chemistry_result(self):
        plots = tuple(
            self._local_chemistry_plot(scope, center, metric_kind)
            for scope in ("angular", "radial")
            for center in ("Fe", "Ni")
            for metric_kind in ("neighbor_count", "neighbor_fraction")
        )
        return AuditResult(
            dataset_id="local.xyz",
            generated_at="2026-07-10T08:30:00+00:00",
            inputs={"structure_count": 2},
            dimensions=(
                AuditDimension(
                    "local_chemistry",
                    "Local chemistry",
                    AuditStatus.AVAILABLE,
                    plots=plots,
                ),
            ),
            overview_metrics={
                "structures": 2,
                "finding_count": 0,
                "local_chemistry": {
                    "available_scopes": ("angular", "radial"),
                    "center_element_count": 2,
                    "sparse_bin_count": 0,
                },
            },
        )

    @staticmethod
    def _select_dimension(widget: TrainingSetAuditWidget, dim_id: str) -> int:
        for row in range(widget.dimension_list.count()):
            if widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole) == dim_id:
                if widget.dimension_list.currentRow() == row:
                    widget._apply_dimension_filter(row)
                else:
                    widget.dimension_list.setCurrentRow(row)
                return row
        raise AssertionError(f"Dimension {dim_id!r} not found in dimension_list")

    def test_local_chemistry_selectors_filter_scope_and_preserve_center_element(self):
        widget = TrainingSetAuditWidget()
        widget.resize(1100, 760)
        widget.show()
        widget.set_result(self._local_chemistry_result())
        self._select_dimension(widget, "local_chemistry")
        widget.page_tabs.setCurrentIndex(0)
        self._app.processEvents()

        self.assertTrue(widget.local_scope_selector.isVisible())
        self.assertTrue(widget.local_center_label.isVisible())
        self.assertTrue(widget.local_center_selector.isVisible())
        self.assertEqual(widget.local_scope_selector.currentData(), "angular")
        self.assertEqual(widget.local_scope_selector.count(), 2)
        self.assertEqual(widget.local_center_selector.count(), 2)
        self.assertEqual(widget.local_center_selector.currentData(), "Fe")
        self.assertEqual(widget.plot_selector.count(), 2)
        self.assertTrue(widget.chart_widget.plot_id.startswith("local_chemistry:angular:Fe:"))
        self.assertEqual(
            widget.analysis_status_label.text(),
            "Scope from the active NEP cutoffs · Angular neighbors · center Fe. "
            "Orange marks low-frequency ranges inside the current data.",
        )

        widget.local_center_selector.setCurrentIndex(1)
        widget.local_scope_selector.setCurrentIndex(1)

        self.assertEqual(widget.local_center_selector.currentData(), "Ni")
        self.assertEqual(widget.plot_selector.count(), 2)
        self.assertTrue(widget.chart_widget.plot_id.startswith("local_chemistry:radial:Ni:"))
        self.assertIn("Radial neighbors", widget.analysis_status_label.text())

        self._select_dimension(widget, "phase_evidence")
        self.assertTrue(widget.local_scope_selector.isHidden())
        self.assertTrue(widget.local_center_selector.isHidden())
        widget.close()

    def test_local_chemistry_status_does_not_stretch_control_row(self):
        widget = TrainingSetAuditWidget()
        widget.resize(1100, 760)
        widget.show()
        widget.set_result(self._local_chemistry_result())
        self._select_dimension(widget, "local_chemistry")
        widget.page_tabs.setCurrentIndex(0)
        self._app.processEvents()

        control_bottom = max(
            widget.local_scope_selector.geometry().bottom(),
            widget.local_center_selector.geometry().bottom(),
            widget.plot_selector.geometry().bottom(),
        )
        self.assertGreater(widget.analysis_status_label.geometry().top(), control_bottom)
        self.assertGreater(
            widget.analysis_status_label.width(),
            widget.plot_selector.width(),
        )
        self.assertLessEqual(
            widget.local_scope_selector.height(),
            widget.local_scope_selector.sizeHint().height(),
        )
        widget.close()

    def test_review_summary_stays_above_compact_action_row(self):
        widget = TrainingSetAuditWidget()
        widget.resize(760, 680)
        widget.show()
        widget.set_result(self._dashboard_result())
        widget._select_coverage_tab("quality", user_triggered=True)
        self._app.processEvents()

        self.assertGreater(
            widget.send_button.geometry().top(),
            widget.review_summary_label.geometry().bottom(),
        )
        self.assertFalse(widget.review_chart.isHidden())
        widget.close()

    def test_model_panel_distinguishes_compute_filtering_from_absent_element_evidence(self):
        result = self._local_chemistry_result()
        local_overview = {
            **result.overview_metrics["local_chemistry"],
            "declared_model_elements": ("H", "Fe", "Ni", "O"),
            "analyzed_model_elements": ("Fe", "Ni"),
            "absent_model_elements": ("H", "O"),
        }
        result = replace(
            result,
            overview_metrics={
                **result.overview_metrics,
                "local_chemistry": local_overview,
            },
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(result)

        self.assertIn("2/4", widget.model_empty_label.text())
        self.assertIn("Fe · Ni", widget.model_empty_label.text())
        self.assertIn("2 model elements are not in this dataset", widget.model_empty_label.text())
        self.assertEqual(widget.model_empty_label.toolTip(), "Absent model elements: H, O")
        self.assertFalse(widget.model_badge_label.isHidden())
        self.assertIn("2/4", widget.model_badge_label.text())
        widget.close()

    def test_local_chemistry_unavailable_hides_selectors_and_shows_parser_reason(self):
        widget = TrainingSetAuditWidget()
        reason = "NEP cutoff line does not match the declared element count."
        result = AuditResult(
            dataset_id="local.xyz",
            generated_at="now",
            inputs={"structure_count": 2},
            dimensions=(
                AuditDimension(
                    "local_chemistry",
                    "Local chemistry",
                    AuditStatus.UNAVAILABLE,
                    reason,
                ),
            ),
            overview_metrics={"structures": 2, "finding_count": 0},
        )

        widget.set_result(result)
        self._select_dimension(widget, "local_chemistry")

        self.assertTrue(widget.local_scope_selector.isHidden())
        self.assertTrue(widget.local_center_label.isHidden())
        self.assertTrue(widget.local_center_selector.isHidden())
        self.assertTrue(widget.plot_selector.isHidden())
        self.assertEqual(widget.analysis_status_label.text(), reason)
        self.assertFalse(widget.chart_widget.has_data)

    def test_local_chemistry_accepts_task_1_metric_payload_field(self):
        result = self._local_chemistry_result()
        task_1_plots = []
        for plot in result.dimensions[0].plots:
            task_1_plot = dict(plot)
            task_1_plot.pop("metric_kind")
            task_1_plot["metric"] = str(task_1_plot["id"]).rsplit(":", 1)[1]
            task_1_plots.append(task_1_plot)
        result = AuditResult(
            dataset_id=result.dataset_id,
            generated_at=result.generated_at,
            inputs=result.inputs,
            dimensions=(
                AuditDimension(
                    "local_chemistry",
                    "Local chemistry",
                    AuditStatus.AVAILABLE,
                    plots=tuple(task_1_plots),
                ),
            ),
            overview_metrics=result.overview_metrics,
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(result)
        self._select_dimension(widget, "local_chemistry")

        self.assertEqual(widget.plot_selector.itemText(0), "Neighbor count")
        self.assertEqual(widget.plot_selector.itemText(1), "Fe neighbor fraction")
        self.assertTrue(widget.chart_widget.plot_id.startswith("local_chemistry:angular:Fe:"))

    def test_dashboard_exposes_approved_layout_contract(self):
        widget = TrainingSetAuditWidget()

        widget.set_result(self._dashboard_result())

        # Physical evidence rail contains real visual dimensions only (no fake Overview or duplicate Composition)
        rail_ids = [
            widget.dimension_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(widget.dimension_list.count())
        ]
        self.assertIn("phase_evidence", rail_ids)
        self.assertIn("label_ranges", rail_ids)
        self.assertIn("distribution_explorer", rail_ids)
        self.assertNotIn("composition", rail_ids)
        self.assertEqual(rail_ids[0], "label_ranges")  # ready dimension sorted before unanalyzed ones
        self.assertEqual(widget.metric_structure_value.text(), "3")
        self.assertEqual(widget.generated_at_label.text(), "Generated 2026-07-10 08:30 UTC")
        self.assertIsInstance(widget.dimension_list, ListWidget)
        self.assertIsInstance(widget.local_scope_selector, ComboBox)
        self.assertIsInstance(widget.local_center_selector, ComboBox)
        self.assertIsInstance(widget.plot_selector, ComboBox)
        self.assertIsInstance(widget.slice_table, TableWidget)
        self.assertEqual(widget.metric_findings_label.text(), "Audit health")
        self.assertIn("severe", widget.metric_findings_value.text())
        self.assertEqual(widget.metric_dimension_label.text(), "System")
        self.assertEqual(widget.metric_dimension_value.text(), "Fe · Ni")
        self.assertEqual(widget.metric_context_label.text(), "Label coverage")
        self.assertEqual(widget.metric_context_value.text(), "E 100% · F 67% · V 0%")
        self.assertEqual(widget.fact_total_atoms_value.text(), "48")
        self.assertEqual(widget.fact_atom_range_value.text(), "16")
        self.assertEqual(widget.fact_atom_center_value.text(), "16.0 / 16.0")
        self.assertFalse(hasattr(widget, "fact_config_value"))
        self.assertIsNone(widget.findChild(QLabel, "inventorySummary"))
        self.assertEqual(
            widget.label_availability_value.text(),
            "Energy 3/3\nForce 2/3\nVirial 0/3",
        )
        self.assertEqual(widget.page_tabs.count(), 1)
        self.assertEqual(widget.page_tabs.tabText(0), "Overview & coverage")
        self.assertTrue(widget.view_picker.isHidden())
        self.assertIn("quality", widget.coverage_pill_buttons)
        self.assertEqual(widget.coverage_pill_buttons["quality"].text(), "Quality check (2)")
        self.assertIs(widget.page_tabs.widget(0), widget.summary_tab)
        self.assertEqual(widget.composition_table.rowCount(), 2)
        self.assertEqual(widget.composition_chart.plot_id, "inventory:composition:Ni")
        self.assertIs(widget.audit_header.parentWidget(), widget)
        self.assertFalse(widget.composition_table.isColumnHidden(0))
        self.assertFalse(widget.composition_table.isColumnHidden(3))
        self.assertFalse(widget.composition_table.isColumnHidden(4))
        self.assertEqual(widget.cooccurrence_table.rowCount(), 2)
        self.assertEqual(widget.cooccurrence_table.columnCount(), 2)
        self.assertEqual(
            widget.cooccurrence_table.delegate.lightCheckedColor.alpha(),
            0,
        )
        self.assertEqual(
            widget.pair_coverage_label.text(),
            "1/1 pairs co-occur · 1/1 binary",
        )
        self.assertIn(
            "co-occurring structures",
            widget.cooccurrence_table.item(0, 1).toolTip(),
        )
        self.assertEqual(
            widget.cooccurrence_table.item(1, 0).background().color().alpha(),
            0,
        )

        widget._selected_overview_elements = ("NotPresent",)
        widget._selected_overview_mode = "element"
        widget._populate_overview_element_sets()

        self.assertEqual(widget.element_sets_table.rowCount(), 0)
        self.assertGreater(widget.element_sets_table.columnWidth(2), 0)
        widget._clear_overview_element_filter()
        # Diagonal always shows total containing structures (never contradictory "—")
        self.assertEqual(widget.cooccurrence_table.item(1, 1).text(), "2")
        self.assertEqual(widget.element_sets_table.rowCount(), 2)
        self.assertEqual(widget.order_summary_values["1"].text(), "33.3% · 1")
        self.assertEqual(widget.order_summary_values["2"].text(), "66.7% · 2")
        self.assertIsNone(widget.findChild(QFrame, "auditSummaryPanel"))
        self.assertIsNone(widget.findChild(QFrame, "auditInventoryPanel"))
        self.assertIsNone(widget.findChild(QFrame, "auditNextActionsPanel"))
        self.assertIsNone(widget.findChild(QFrame, "auditDatasetFactsPanel"))
        self.assertEqual(widget.chart_widget.plot_id, "label_ranges:max_force")
        # Both review and sparse coverage topics surface in Issues & gaps
        self.assertEqual(widget.slice_table.rowCount(), 2)
        self.assertEqual(widget.audit_header.objectName(), "auditHeader")
        self.assertEqual(widget.dimension_rail.objectName(), "auditDimensionRail")
        self.assertEqual(widget.metric_band.objectName(), "auditMetricBand")
        self.assertEqual(widget.analysis_panel.objectName(), "auditAnalysisPanel")
        self.assertEqual(widget.findings_panel.objectName(), "auditFindingsPanel")
        self.assertEqual(widget.cooccurrence_panel.objectName(), "auditCooccurrencePanel")

    def test_overview_dataset_facts_use_existing_inventory_without_another_scan(self):
        result = self._dashboard_result()
        inventory = replace(
            result.inventory,
            structure_count=4,
            atom_counts=((16, 1), (32, 2), (64, 1)),
            config_types=(("bulk", 3),),
            missing_config_type_count=1,
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(replace(result, inventory=inventory))

        self.assertEqual(widget.fact_total_atoms_value.text(), "144")
        self.assertEqual(widget.fact_atom_range_value.text(), "16–64")
        self.assertEqual(widget.fact_atom_center_value.text(), "36.0 / 32.0")
        self.assertFalse(hasattr(widget, "fact_config_value"))

    def test_overview_matrix_reveals_elements_related_to_selected_pair(self):
        result = self._dashboard_result()
        inventory = DatasetInventory(
            structure_count=15,
            elements=("Al", "Co", "Fe", "Ni"),
            composition_points=(
                CompositionPoint(
                    reduced_counts=(0, 0, 1, 0),
                    fractions=(0.0, 0.0, 1.0, 0.0),
                    structure_count=1,
                    share=1 / 15,
                    structure_indices=(0,),
                ),
                CompositionPoint(
                    reduced_counts=(0, 0, 1, 1),
                    fractions=(0.0, 0.0, 0.5, 0.5),
                    structure_count=2,
                    share=2 / 15,
                    structure_indices=(1, 2),
                ),
                CompositionPoint(
                    reduced_counts=(1, 0, 1, 1),
                    fractions=(1 / 3, 0.0, 1 / 3, 1 / 3),
                    structure_count=3,
                    share=3 / 15,
                    structure_indices=(3, 4, 5),
                ),
                CompositionPoint(
                    reduced_counts=(1, 1, 1, 1),
                    fractions=(0.25, 0.25, 0.25, 0.25),
                    structure_count=4,
                    share=4 / 15,
                    structure_indices=(6, 7, 8, 9),
                ),
                CompositionPoint(
                    reduced_counts=(1, 0, 0, 1),
                    fractions=(0.5, 0.0, 0.0, 0.5),
                    structure_count=5,
                    share=5 / 15,
                    structure_indices=(10, 11, 12, 13, 14),
                ),
            ),
            atom_counts=((16, 15),),
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(replace(result, inventory=inventory))

        self.assertEqual(
            widget.pair_coverage_label.text(),
            "6/6 pairs co-occur · 2/6 binary",
        )
        self.assertIn(
            "9 co-occurring structures",
            widget.cooccurrence_table.item(2, 3).toolTip(),
        )
        self.assertEqual(
            widget.cooccurrence_table.item(3, 2).background().color().alpha(),
            0,
        )
        jet_colors = {
            widget._overview_heat_color(value, 100).name()
            for value in (1, 5, 20, 50, 100)
        }
        self.assertGreaterEqual(len(jet_colors), 4)
        self.assertEqual(widget._overview_heat_color(100, 100).name(), "#005a61")
        self.assertEqual(widget.order_summary_values["1"].text(), "6.7% · 1")
        self.assertEqual(widget.order_summary_values["2"].text(), "46.7% · 7")
        self.assertEqual(widget.order_summary_values["3"].text(), "20.0% · 3")
        self.assertEqual(widget.order_summary_values["4+"].text(), "26.7% · 4")

        # Clicking an upper-triangle pair filters exact sets AND enables direct structure view
        emitted = []
        widget.selectStructuresSignal.connect(emitted.append)
        widget.cooccurrence_table.cellClicked.emit(2, 3)

        self.assertEqual(widget.element_sets_table.rowCount(), 3)
        self.assertIn("9 co-occurring structures", widget.element_sets_summary_label.text())
        self.assertIn("2 exact binary structures", widget.element_sets_summary_label.text())
        self.assertIn("Fe + Ni", widget.matrix_selection_label.text())
        # Count remains legible instead of being overwritten by a checkmark
        self.assertEqual(widget.cooccurrence_table.item(2, 3).text(), "9")
        self.assertTrue(widget.cooccurrence_table.item(2, 3).isSelected())
        self.assertFalse(widget.cooccurrence_table.delegate.selectedRows)
        self.assertTrue(widget.view_element_set_button.isEnabled())
        widget.view_element_set_button.click()
        self.assertEqual(len(emitted), 1)
        self.assertEqual(len(emitted[0]), 9)
        self.assertFalse(widget.clear_element_filter_button.isHidden())

        # Clicking the same cell again clears the filter cleanly
        widget.cooccurrence_table.cellClicked.emit(2, 3)

        self.assertEqual(widget.element_sets_table.rowCount(), 5)
        self.assertEqual(
            widget.matrix_selection_label.text(),
            "Click any cell to filter and view matching structures",
        )
        self.assertFalse(widget.view_element_set_button.isEnabled())

    def test_dashboard_exposes_backend_and_render_timings_without_cluttering_panels(self):
        result = self._dashboard_result()
        result = replace(
            result,
            overview_metrics={
                **result.overview_metrics,
                "timings_ms": {
                    "total": 1234.5,
                    "preparation": 400.0,
                    "finalization": 100.0,
                    "stages": {
                        "record_extraction": 300.0,
                        "data_quality": 500.0,
                    },
                },
                "data_quality": {
                    "timings_ms": {
                        "total": 500.0,
                        "stages": {
                            "structure_contracts": 420.0,
                            "minimum_distance_scan": 16.0,
                        },
                    },
                },
            },
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(result)

        self.assertIn("Audit 1.23 s", widget.generated_at_label.text())
        self.assertIn("Backend total: 1234.5 ms", widget.generated_at_label.toolTip())
        self.assertIn("data_quality: 500.0 ms", widget.generated_at_label.toolTip())
        self.assertIn("structure_contracts: 420.0 ms", widget.generated_at_label.toolTip())
        self.assertGreaterEqual(widget._last_render_timings_ms["total"], 0.0)

    def test_dimension_selection_updates_plots_findings_and_unavailable_reason(self):
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())

        self._select_dimension(widget, "label_ranges")
        self.assertEqual(widget.plot_selector.count(), 1)
        self.assertEqual(widget.chart_widget.plot_id, "label_ranges:max_force")
        self.assertEqual(widget.slice_table.rowCount(), 2)
        self.assertEqual(len(widget._all_topics), 2)
        self.assertFalse(widget.chart_widget.isHidden())

        self._select_dimension(widget, "phase_evidence")
        self.assertTrue(widget.chart_widget.isHidden())
        self.assertIn("unavailable", widget.analysis_status_label.text().lower())

    def test_composition_map_shows_complete_phase_evidence_and_drilldown(self):
        result = replace(
            self._dashboard_result(),
            phase_inventory=PhaseInventory(
                schema_version="phase-inventory-v2",
                method_id="adaptive-cna-ordering-v1",
                reference_bank_id="aflow-l12-laves-v1",
                analysis_strategy="all-structures-v1",
                source_structure_count=3,
                analyzed_structure_count=3,
                analyzed_atom_count=48,
                composition_points=(
                    CompositionPhaseEvidence(
                        reduced_counts=(1, 0),
                        source_structure_count=1,
                        analyzed_structure_count=1,
                        analyzed_atom_count=16,
                        local_phase_fractions=(("fcc", 0.875), ("hcp", 0.0), ("bcc", 0.0), ("unresolved", 0.125)),
                        structure_phase_fractions=(("fcc", 1.0),),
                        confidence_counts=(("strong", 1),),
                        structures=(
                            StructurePhaseEvidence(
                                source_index=0,
                                atom_count=16,
                                phase_label="fcc",
                                confidence_state="strong",
                                local_phase_fractions=(("fcc", 0.875), ("hcp", 0.0), ("bcc", 0.0), ("unresolved", 0.125)),
                            ),
                        ),
                    ),
                    CompositionPhaseEvidence(
                        reduced_counts=(1, 1),
                        source_structure_count=2,
                        analyzed_structure_count=2,
                        analyzed_atom_count=32,
                        local_phase_fractions=(("fcc", 0.125), ("hcp", 0.0), ("bcc", 0.3125), ("unresolved", 0.5625)),
                        structure_phase_fractions=(("bcc", 0.5), ("unresolved", 0.5)),
                        confidence_counts=(("mixed", 1), ("unresolved", 1)),
                        structures=(
                            StructurePhaseEvidence(
                                source_index=1,
                                atom_count=16,
                                phase_label="bcc",
                                confidence_state="mixed",
                                local_phase_fractions=(("fcc", 0.25), ("hcp", 0.0), ("bcc", 0.625), ("unresolved", 0.125)),
                            ),
                            StructurePhaseEvidence(
                                source_index=2,
                                atom_count=16,
                                phase_label="unresolved",
                                confidence_state="unresolved",
                                local_phase_fractions=(("fcc", 0.0), ("hcp", 0.0), ("bcc", 0.0), ("unresolved", 1.0)),
                            ),
                        ),
                    ),
                ),
            ),
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(result)

        self.assertTrue(widget.composition_phase_summary_label.isHidden())
        self.assertEqual(widget.composition_chart._plot["kind"], "composition_stems")
        self.assertEqual(widget.composition_table.columnCount(), 5)
        self.assertIn("atoms", widget.composition_table.item(0, 3).text())
        self.assertEqual(widget.analyze_structure_evidence_button.text(), "Analyze remaining")
        widget.finish_phase_analysis(result)
        self.assertEqual(widget.composition_view_selector.currentData(), "count")
        widget.composition_evidence_button.click()
        with patch.object(
            widget,
            "_populate_composition_table",
            wraps=widget._populate_composition_table,
        ) as populate_table:
            widget.finish_phase_analysis(result)
            populate_table.reset_mock()
            widget.composition_view_selector.setCurrentIndex(
                widget.composition_view_selector.findData("count")
            )
            widget.composition_view_selector.setCurrentIndex(
                widget.composition_view_selector.findData("structural")
            )
            populate_table.assert_not_called()
        self.assertEqual(widget.composition_view_selector.currentData(), "structural")
        self.assertEqual(
            widget.composition_chart.plot_id,
            "inventory:composition-phase:Ni",
        )
        self.assertEqual(widget.composition_chart._plot["counts"], (1.0, 2.0))
        self.assertIn("Bar height is the sample count", widget.composition_phase_summary_label.text())

        selected = []
        widget.selectStructuresSignal.connect(selected.append)
        widget.composition_phase_selector.setCurrentIndex(1)
        widget.composition_show_button.click()

        self.assertEqual(selected, [[1]])
        self.assertIn("Mixed local structure", widget.composition_show_button.text())

        phase_row = next(
            row
            for row in range(widget.dimension_list.count())
            if widget.dimension_list.item(row).data(Qt.ItemDataRole.UserRole)
            == "phase_evidence"
        )
        widget.dimension_list.setCurrentRow(phase_row)
        self.assertEqual(widget.plot_selector.count(), 2)
        self.assertEqual(widget.chart_widget.plot_id, "phase_evidence:structure_labels")
        self.assertEqual(
            widget.chart_widget._plot["bar_ids"],
            ("fcc", "mixed", "unresolved"),
        )
        widget.plot_selector.setCurrentIndex(1)
        self.assertEqual(widget.chart_widget.plot_id, "phase_evidence:formula_to_phase")
        self.assertEqual(widget.chart_widget._plot["kind"], "category_share_stacks")
        self.assertNotIn(
            "phase_evidence:confidence",
            [p["id"] for p in widget._active_plots],
        )

    def test_pending_phase_analysis_reports_full_progress_without_sampling_claims(self):
        base = self._dashboard_result()
        pending = replace(
            base,
            overview_metrics={
                **base.overview_metrics,
                "phase_inventory": {
                    "available": False,
                    "status": "pending",
                    "analyzed_structures": 0,
                },
            },
        )
        widget = TrainingSetAuditWidget()

        widget.set_result(pending)
        widget.start_phase_analysis(3)
        widget.update_phase_analysis_progress(2, 3)

        self.assertFalse(widget.composition_phase_progress.isHidden())
        self.assertFalse(widget.composition_map_progress.isHidden())
        self.assertEqual(widget.composition_phase_progress.value(), 67)
        self.assertEqual(widget.composition_map_progress.value(), 67)
        self.assertIn("2/3 structures", widget.analysis_status_label.text())
        self.assertNotIn("sampled", widget.analysis_status_label.text())
        self.assertEqual(widget.composition_chart.plot_id, "inventory:composition:Ni")
        phase_row = self._select_dimension(widget, "phase_evidence")
        self.assertIn("Analyzing...", widget.dimension_list.item(phase_row).text())

    def test_composition_target_distinguishes_supported_thin_and_missing_points(self):
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())
        self.assertEqual(widget.target_table.rowCount(), 0)
        self.assertTrue(widget.target_table.isHidden())
        widget.target_points_edit.setText("0, 25, 50")
        widget.target_quantity_rule_check.setChecked(True)
        widget.target_minimum_count_spin.setValue(2)

        widget.apply_target_button.click()

        self.assertEqual(widget.target_table.rowCount(), 3)
        self.assertEqual(widget.target_table.item(0, 2).text(), "Below your quantity rule")
        self.assertEqual(widget.target_table.item(1, 2).text(), "No exact composition sample")
        self.assertEqual(widget.target_table.item(2, 2).text(), "Meets your quantity rule")
        self.assertEqual(widget.target_chart.plot_id, "inventory:composition:Ni")

    def test_blank_target_key_points_uses_existing_fraction_points_in_range(self):
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())
        widget.target_points_edit.clear()

        widget.apply_target_button.click()

        self.assertEqual(widget.target_table.rowCount(), 2)
        self.assertIn("No key points entered", widget.target_result_summary_label.text())
        self.assertEqual(widget.target_table.item(0, 0).text(), "0.00%")
        self.assertEqual(widget.target_table.item(1, 0).text(), "50.00%")

    def test_target_structure_family_distinguishes_missing_metadata(self):
        widget = TrainingSetAuditWidget()
        result = replace(
            self._dashboard_result(),
            inventory=DatasetInventory(
                structure_count=3,
                elements=("Fe", "Ni"),
                composition_points=(
                    CompositionPoint(
                        (1, 1),
                        (0.5, 0.5),
                        3,
                        1.0,
                        (0, 1, 2),
                        config_types=(("bulk", 2),),
                        config_type_indices=(("bulk", (0, 1)),),
                        missing_config_type_count=1,
                    ),
                ),
                config_types=(("bulk", 2),),
                missing_config_type_count=1,
            ),
        )
        widget.set_result(result)
        widget.target_points_edit.setText("50")
        widget.target_config_types_edit.setText("bulk, vacancy")

        widget.apply_target_button.click()

        self.assertEqual(widget.target_table.rowCount(), 2)
        self.assertEqual(widget.target_table.item(0, 2).text(), "Exact samples available")
        self.assertEqual(
            widget.target_table.item(1, 2).text(),
            "Metadata incomplete; cannot fully evaluate",
        )

    def test_multinary_chart_aggregates_exact_compositions_at_same_element_fraction(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="ternary.xyz",
            generated_at="now",
            inputs={"structure_count": 9},
            overview_metrics={"structures": 9},
            inventory=DatasetInventory(
                structure_count=9,
                elements=("Co", "Ni", "V"),
                composition_points=(
                    CompositionPoint((1, 1, 0), (0.5, 0.5, 0.0), 3, 3 / 9, (0, 1, 2)),
                    CompositionPoint((1, 3, 0), (0.25, 0.75, 0.0), 2, 2 / 9, (3, 4)),
                    CompositionPoint((2, 1, 1), (0.5, 0.25, 0.25), 4, 4 / 9, (5, 6, 7, 8)),
                ),
            ),
        )

        widget.set_result(result)

        # Pure-geometry 3-element datasets now default to the ternary composition simplex
        self.assertTrue(widget.composition_ternary_toggle.isChecked())
        self.assertEqual(widget.composition_chart._plot["kind"], "ternary_composition")
        # Toggling off switches to the 1D one-element projection aggregation
        widget.composition_ternary_toggle.click()

        self.assertEqual(widget.composition_chart._plot["x_values"], (0.0, 0.25))
        self.assertEqual(widget.composition_chart._plot["counts"], (5.0, 4.0))
        self.assertEqual(widget.composition_table.rowCount(), 3)
        self.assertEqual(widget.target_table.rowCount(), 0)
        self.assertIn("one-element projection", widget.composition_map_hint.text())

    def test_composition_table_hands_exact_point_indices_to_dataset_display(self):
        widget = TrainingSetAuditWidget()
        received = []
        widget.selectStructuresSignal.connect(received.append)
        widget.set_result(self._dashboard_result())

        widget.composition_table.selectRow(0)
        widget.composition_show_button.click()

        self.assertEqual(received, [[1, 2]])

    def test_composition_map_keeps_counts_default_and_requests_optional_evidence(self):
        widget = TrainingSetAuditWidget()
        requests = []
        widget.requestStructureEvidenceSignal.connect(lambda: requests.append(True))

        widget.set_result(self._dashboard_result())

        self.assertEqual(widget.composition_view_selector.count(), 1)
        self.assertEqual(widget.composition_view_selector.currentData(), "count")
        self.assertFalse(widget.analyze_structure_evidence_button.isHidden())
        widget.analyze_structure_evidence_button.click()
        self.assertEqual(requests, [True])

    def test_overview_element_set_has_direct_structure_action(self):
        widget = TrainingSetAuditWidget()
        received = []
        widget.selectStructuresSignal.connect(received.append)
        widget.set_result(self._dashboard_result())

        self.assertEqual(widget.element_sets_table.item(0, 0).text(), "Fe–Ni")
        self.assertEqual(widget.element_sets_table.item(0, 1).text(), "2")
        self.assertEqual(widget.element_sets_table.item(0, 2).text(), "66.67%")
        widget.element_sets_table.selectRow(0)
        self.assertEqual(widget.view_element_set_button.text(), "View 2 structures")
        self.assertGreaterEqual(
            widget.view_element_set_button.minimumWidth(),
            widget.view_element_set_button.sizeHint().width(),
        )
        widget.view_element_set_button.click()

        self.assertEqual(received, [[1, 2]])

    def test_related_sparse_bins_are_grouped_into_one_topic(self):
        widget = TrainingSetAuditWidget()
        slices = tuple(
            AuditSlice(
                id=f"composition:Fe:{label}",
                title=f"Sparse Fe bin {label}",
                dimension_id="composition",
                severity=AuditSeverity.HIGH,
                bias_type=AuditBiasType.SPARSITY,
                structure_indices=indices,
                observed="Observed.",
                interpretation="Interpretation.",
                limit="Limit.",
            )
            for label, indices in (("0-5%", (0,)), ("5-20%", (1,)))
        )
        widget.set_result(
            AuditResult(
                dataset_id="grouped.xyz",
                generated_at="now",
                inputs={"structure_count": 10},
                dimensions=(
                    AuditDimension(
                        "composition",
                        "Composition",
                        AuditStatus.AVAILABLE,
                        plots=(self._histogram("composition:Fe", "Fe concentration"),),
                    ),
                ),
                slices=slices,
                overview_metrics={"structures": 10},
            )
        )

        # Sparse composition bins still consolidate into one topic in _all_topics,
        # while the signal-only Quality Check queue excludes histogram sparsity noise.
        self.assertEqual(len(widget._all_topics), 1)
        self.assertEqual(len(widget._all_topics[0].source_slices), 2)
        self.assertEqual(widget._all_topics[0].category, "thin")
        self.assertEqual(widget.slice_table.rowCount(), 0)

    def test_set_result_resets_to_summary_and_first_topic(self):
        widget = TrainingSetAuditWidget()
        first_result = self._dashboard_result()
        second_result = AuditResult(
            dataset_id="second.xyz",
            generated_at=first_result.generated_at,
            inputs=first_result.inputs,
            dimensions=first_result.dimensions,
            slices=first_result.slices,
            overview_metrics=first_result.overview_metrics,
        )
        widget.set_result(first_result)
        widget.slice_table.selectRow(1)
        widget._select_coverage_tab("quality", user_triggered=True)
        self.assertEqual(widget._active_coverage_tab, "quality")

        widget.set_result(second_result)

        self.assertEqual(widget.page_tabs.currentIndex(), 0)
        self.assertNotEqual(widget._active_coverage_tab, "quality")
        self.assertEqual(widget.slice_table.currentRow(), 0)
        self.assertEqual(widget.selected_topic_label.text(), widget._topics[0].title)
        self.assertEqual(widget.slice_table.rowCount(), 2)

    def test_review_queue_summarizes_duplicates_without_spam_and_namespaces_states(self):
        defect_slice = AuditSlice(
            id="data_quality:net_force_imbalance",
            title="Non-zero net force (momentum drift)",
            dimension_id="data_quality",
            severity=AuditSeverity.MEDIUM,
            bias_type=AuditBiasType.RISK_CONCENTRATION,
            finding_kind=AuditFindingKind.REVIEW,
            structure_indices=(0,),
            observed="One structure has a net force drift.",
            interpretation="Inspect SCF convergence.",
            limit="Threshold-based check.",
        )
        duplicate_slice = AuditSlice(
            id="data_quality:exact_duplicates",
            title="Repeated geometries",
            dimension_id="data_quality",
            severity=AuditSeverity.HIGH,
            bias_type=AuditBiasType.REDUNDANCY,
            finding_kind=AuditFindingKind.REVIEW,
            structure_indices=(0, 1, 2, 3),
            observed="Four structures belong to two repeated-geometry groups.",
            interpretation="Review provenance.",
            limit="Repeated structures may be intentional.",
        )

        def result(dataset_id):
            return AuditResult(
                dataset_id=dataset_id,
                generated_at="now",
                inputs={"structure_count": 4},
                slices=(defect_slice, duplicate_slice),
                overview_metrics={
                    "structures": 4,
                    "data_quality": {
                        "duplicate_group_count": 2,
                        "duplicate_groups": ((0, 1), (2, 3)),
                        "clean_duplicate_groups": ((0, 1), (2, 3)),
                        "redundant_duplicate_indices": (1, 3),
                    },
                },
            )

        widget = TrainingSetAuditWidget()
        emitted = []
        widget.selectStructuresSignal.connect(emitted.append)
        widget.set_result(result("first.xyz"))

        # Clean duplicate groups summarize in the bottom bar instead of spamming rows
        self.assertEqual(widget.slice_table.rowCount(), 1)
        self.assertFalse(widget.duplicate_summary_bar.isHidden())
        self.assertIn("2", widget.duplicate_summary_label.text())
        widget.select_redundant_duplicates_button.click()
        widget.select_all_duplicates_button.click()
        self.assertEqual(emitted, [[1, 3], [0, 1, 2, 3]])

        self.assertEqual(widget.slice_table.item(0, 4).text(), "To review")
        widget.ignore_topic_button.click()
        self.assertEqual(widget.slice_table.item(0, 4).text(), "Ignored")

        second = result("second.xyz")
        second.overview_metrics["data_quality"]["redundant_duplicate_indices"] = ()
        widget.set_result(second)
        self.assertEqual(widget.slice_table.item(0, 4).text(), "To review")
        self.assertFalse(widget.select_redundant_duplicates_button.isEnabled())
        widget.select_redundant_duplicates_button.click()
        self.assertEqual(emitted, [[1, 3], [0, 1, 2, 3]])

    def test_topic_categories_use_approved_foreground_colors(self):
        from NepTrainKit.ui.views.audit.stylesheet import PILL_FG_ROLE, TOPIC_CATEGORY_COLORS

        widget = TrainingSetAuditWidget()
        slices = (
            AuditSlice(
                id="data_quality:nonfinite_labels",
                title="Non-finite label values",
                dimension_id="data_quality",
                severity=AuditSeverity.HIGH,
                bias_type=AuditBiasType.RISK_CONCENTRATION,
                finding_kind=AuditFindingKind.BLOCKER,
                structure_indices=(0,),
                observed="Observed.",
                interpretation="Interpretation.",
                limit="Limit.",
            ),
            AuditSlice(
                id="custom:risk",
                title="Risk topic",
                dimension_id="custom",
                severity=AuditSeverity.INFO,
                bias_type=AuditBiasType.RISK_CONCENTRATION,
                structure_indices=(0,),
                observed="Observed.",
                interpretation="Interpretation.",
                limit="Limit.",
            ),
            AuditSlice(
                id="custom:sparsity",
                title="Sparsity topic",
                dimension_id="custom",
                severity=AuditSeverity.INFO,
                bias_type=AuditBiasType.SPARSITY,
                structure_indices=(0,),
                observed="Observed.",
                interpretation="Interpretation.",
                limit="Limit.",
            ),
            AuditSlice(
                id="custom:info",
                title="Info topic",
                dimension_id="custom",
                severity=AuditSeverity.INFO,
                bias_type=AuditBiasType.INFORMATIONAL,
                structure_indices=(0,),
                observed="Observed.",
                interpretation="Interpretation.",
                limit="Limit.",
            ),
        )
        widget.set_result(
            AuditResult(
                dataset_id="colors.xyz",
                generated_at="now",
                inputs={"structure_count": 1},
                slices=slices,
            )
        )

        self.assertEqual(widget.slice_table.rowCount(), 2)
        self.assertEqual(
            widget.slice_table.item(0, 0).data(PILL_FG_ROLE).name(),
            TOPIC_CATEGORY_COLORS["blocker"][0].name(),
        )
        self.assertEqual(
            widget.slice_table.item(1, 0).data(PILL_FG_ROLE).name(),
            TOPIC_CATEGORY_COLORS["review"][0].name(),
        )
        self.assertEqual(
            {topic.category for topic in widget._all_topics},
            {"blocker", "review", "thin", "info"},
        )

    def test_findings_columns_adapt_and_restore_without_horizontal_scrolling(self):
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())
        widget._select_coverage_tab("quality", user_triggered=True)
        widget.resize(1280, 820)
        widget.show()
        self._app.processEvents()

        self.assertFalse(widget.slice_table.isColumnHidden(2))
        self.assertTrue(widget.slice_table.isColumnHidden(3))
        self.assertEqual(
            widget.slice_table.horizontalHeader().sectionResizeMode(2),
            QHeaderView.ResizeMode.ResizeToContents,
        )
        self.assertGreaterEqual(
            widget.slice_table.horizontalHeader().minimumSectionSize(),
            64,
        )

        widget.resize(960, 680)
        self._app.processEvents()

        self.assertFalse(widget.slice_table.isColumnHidden(2))
        self.assertTrue(widget.slice_table.isColumnHidden(3))
        self.assertEqual(
            widget.slice_table.horizontalScrollBarPolicy(),
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        self.assertFalse(widget.slice_table.horizontalScrollBar().isVisible())

        widget.setFixedWidth(760)
        widget.resize(760, 680)
        self._app.processEvents()

        self.assertFalse(widget.slice_table.isColumnHidden(2))
        self.assertTrue(widget.slice_table.isColumnHidden(3))
        self.assertFalse(widget.slice_table.horizontalScrollBar().isVisible())
        widget.close()

    def test_overview_matrix_fills_available_space_without_page_scroll(self):
        widget = TrainingSetAuditWidget()
        counts = (100_000, 50_000, 12_000, 8_000, 3_331)
        fractions = (
            (0.20, 0.20, 0.20, 0.20, 0.20),
            (0.50, 0.25, 0.25, 0.00, 0.00),
            (1.00, 0.00, 0.00, 0.00, 0.00),
            (0.00, 1.00, 0.00, 0.00, 0.00),
            (0.00, 0.00, 1.00, 0.00, 0.00),
        )
        inventory = DatasetInventory(
            structure_count=173_331,
            elements=("Fe", "Co", "Ni", "Ta", "Al"),
            composition_points=tuple(
                CompositionPoint(
                    reduced_counts=tuple(round(value * 100) for value in point),
                    fractions=point,
                    structure_count=count,
                    share=count / 173_331,
                    structure_indices=(index,),
                )
                for index, (count, point) in enumerate(zip(counts, fractions))
            ),
            atom_counts=((64, 173_331),),
        )
        widget.set_result(replace(self._dashboard_result(), inventory=inventory))
        widget._select_coverage_tab("comp", user_triggered=True)
        widget.resize(999, 650)
        widget.show()
        self._app.processEvents()

        self.assertTrue(widget.cooccurrence_table.isVisible())
        self.assertEqual(
            widget.overview_columns.direction(),
            QBoxLayout.Direction.LeftToRight,
        )
        self.assertEqual(widget.cooccurrence_table.rowCount(), 5)
        self.assertEqual(widget.element_sets_table.rowCount(), 5)
        self.assertEqual(
            widget.element_sets_table.horizontalHeader().sectionResizeMode(1),
            QHeaderView.ResizeMode.Fixed,
        )
        self.assertEqual(
            widget.element_sets_table.horizontalHeader().sectionResizeMode(2),
            QHeaderView.ResizeMode.Fixed,
        )
        share_widths = [
            widget.element_sets_table.fontMetrics().horizontalAdvance(
                widget.element_sets_table.horizontalHeaderItem(2).text()
            ),
            *(
                widget.element_sets_table.fontMetrics().horizontalAdvance(
                    widget.element_sets_table.item(row, 2).text()
                )
                for row in range(widget.element_sets_table.rowCount())
            ),
        ]
        self.assertGreaterEqual(
            widget.element_sets_table.columnWidth(2),
            max(share_widths) + 40,
        )
        self.assertFalse(hasattr(widget, "summary_scroll"))
        self.assertFalse(
            widget.element_sets_table.scrollDelagate.vScrollBar._isForceHidden
        )
        matrix_width = sum(
            widget.cooccurrence_table.columnWidth(column)
            for column in range(widget.cooccurrence_table.columnCount())
        )
        matrix_height = sum(
            widget.cooccurrence_table.rowHeight(row)
            for row in range(widget.cooccurrence_table.rowCount())
        )
        table = widget.cooccurrence_table
        cell_sizes = {
            *(table.columnWidth(column) for column in range(table.columnCount())),
            *(table.rowHeight(row) for row in range(table.rowCount())),
        }
        if len(cell_sizes) == 1 and max(cell_sizes) <= training_set_audit._OVERVIEW_MAX_CELL:
            # Few elements: square cells stop at the cap instead of
            # stretching into banner-sized blocks.
            self.assertLessEqual(matrix_width, table.viewport().width())
            self.assertLessEqual(matrix_height, table.viewport().height())
        else:
            self.assertLessEqual(
                abs(matrix_width - table.viewport().width()),
                table.columnCount(),
            )
            self.assertLessEqual(
                abs(matrix_height - table.viewport().height()),
                table.rowCount(),
            )

        evidence_button = widget.analyze_structure_evidence_button
        self.assertGreaterEqual(evidence_button.width(), evidence_button.sizeHint().width())
        self.assertLessEqual(
            evidence_button.geometry().right(),
            widget.coverage_stage_card.contentsRect().right(),
        )
        longest_view_text = max(
            widget.composition_view_selector.fontMetrics().horizontalAdvance(
                widget.composition_view_selector.itemText(index)
            )
            for index in range(widget.composition_view_selector.count())
        )
        self.assertGreaterEqual(
            widget.composition_view_selector.minimumWidth(),
            longest_view_text + 48,
        )

        widget.resize(1100, 760)
        self._app.processEvents()
        self.assertEqual(
            widget.overview_columns.direction(),
            QBoxLayout.Direction.LeftToRight,
        )
        widget.close()

    def test_selection_updates_evidence_and_selected_count_without_auto_handoff(self):
        widget = TrainingSetAuditWidget()
        received = []
        widget.selectStructuresSignal.connect(received.append)
        widget.set_result(self._dashboard_result())

        widget.slice_table.selectRow(1)

        self.assertIn("0.05 eV/Å", widget.observed_label.toPlainText())
        self.assertEqual(
            widget.send_button.text(),
            "Inspect 2 frames in Dataset Display",
        )
        widget.chart_widget.selectedGroupSignal.emit([0, 1, 2])
        self.assertEqual(widget.chart_selection_label.text(), "Chart selection: 3 structures")
        self.assertTrue(widget.chart_send_button.isEnabled())
        self.assertEqual(received, [])

    def test_review_topic_opens_its_related_distribution(self):
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())
        widget._select_coverage_tab("quality", user_triggered=True)
        widget.slice_table.selectRow(0)

        widget.view_distribution_button.click()

        self.assertEqual(widget.page_tabs.currentIndex(), 0)
        self.assertEqual(widget._active_coverage_tab, "pair")
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.pair_rmin_card)

    def test_empty_result_keeps_dimensions_and_shows_exact_reasons(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="a-very-long-dataset-name-that-must-not-break-the-header.xyz",
            generated_at="now",
            inputs={"structure_count": 0},
            dimensions=(
                AuditDimension("composition", "Composition", AuditStatus.UNAVAILABLE, "No structures are loaded."),
                AuditDimension("label_ranges", "Label ranges", AuditStatus.UNAVAILABLE, "No labels are available."),
            ),
            slices=(),
            overview_metrics={"structures": 0, "finding_count": 0, "severity_counts": {}},
        )

        widget.set_result(result)
        self._select_dimension(widget, "label_ranges")

        self.assertEqual(widget.dimension_list.count(), 3)
        self.assertEqual(widget.metric_structure_value.text(), "0")
        self.assertEqual(widget.slice_table.rowCount(), 0)
        self.assertEqual(widget.analysis_status_label.text(), "No labels are available.")
        self.assertIn("No pre-training data-quality defects detected", widget.findings_empty_label.text())

    def test_no_result_starts_quiet_and_set_result_restores_dashboard(self):
        widget = TrainingSetAuditWidget()

        self.assertFalse(widget.no_dataset_state.isHidden())
        self.assertFalse(widget.no_dataset_action_button.isHidden())
        self.assertIn("Dataset Display", widget.no_dataset_hint.text())
        self.assertTrue(widget.audit_header.isHidden())
        self.assertTrue(widget.dashboard_body.isHidden())
        self.assertEqual(widget.dimension_list.count(), 0)
        self.assertEqual(widget.slice_table.rowCount(), 0)
        self.assertFalse(widget.chart_widget.has_data)
        self.assertFalse(widget.send_button.isEnabled())

        widget.set_result(self._dashboard_result())

        self.assertTrue(widget.no_dataset_state.isHidden())
        self.assertTrue(widget.no_dataset_panel.isHidden())
        self.assertFalse(widget.audit_header.isHidden())
        self.assertFalse(widget.dashboard_body.isHidden())
        self.assertEqual(widget.dimension_list.count(), 3)
        self.assertFalse(widget.chart_widget.isHidden())

    def test_empty_state_reserves_full_wrapped_hint_height(self):
        widget = TrainingSetAuditWidget()
        widget.resize(600, 260)
        widget.show()
        self._app.processEvents()

        hint = widget.no_dataset_hint
        self.assertGreaterEqual(widget.no_dataset_panel.width(), 430)
        self.assertGreaterEqual(
            widget.no_dataset_state.height(),
            widget.no_dataset_state.sizeHint().height(),
        )
        self.assertGreater(hint.width(), 0)
        self.assertGreaterEqual(hint.height(), hint.heightForWidth(hint.width()))

    def test_empty_state_remeasures_hint_after_late_font_polish(self):
        widget = TrainingSetAuditWidget()
        widget.no_dataset_hint.setStyleSheet("font-size: 24px;")
        widget.resize(1151, 651)
        widget.show()
        self._app.processEvents()
        self._app.processEvents()

        hint = widget.no_dataset_hint
        self.assertGreaterEqual(
            hint.minimumHeight(),
            hint.heightForWidth(hint.width()),
        )

    def test_audit_failure_offers_retry_and_resets_on_loading(self):
        widget = TrainingSetAuditWidget()
        requests = []
        widget.rerunAuditSignal.connect(lambda: requests.append(True))
        widget.set_loading("a.xyz")
        widget.set_error("read failed")
        self.assertEqual(widget.no_dataset_hint.text(), "read failed")
        self.assertFalse(widget.retry_audit_button.isHidden())
        widget.retry_audit_button.click()
        self.assertEqual(requests, [True])
        widget.set_loading("a.xyz")
        self.assertTrue(widget.retry_audit_button.isHidden())

    def test_overview_missing_labels_keep_source_indices_and_review_navigation(self):
        from NepTrainKit.core.audit.result import AuditScope, AuditScopeKind

        widget = TrainingSetAuditWidget()
        base = self._dashboard_result()
        base.overview_metrics["label_ranges"]["missing_indices"] = {"force": (17,)}
        result = replace(base, scope=AuditScope(AuditScopeKind.CUSTOM, (4, 9, 17), 18))
        selected = []
        widget.selectStructuresSignal.connect(selected.append)
        widget.set_result(result)
        self.assertTrue(widget.label_gap_buttons["energy"].isHidden())
        widget.label_gap_buttons["force"].click()
        widget.label_gap_buttons["virial"].click()
        self.assertEqual(selected, [[17], [4, 9, 17]])
        widget.overview_review_button.click()
        self.assertEqual(widget._active_coverage_tab, "quality")
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.quality_stage_page)

    def test_empty_state_open_action_requests_dataset_picker(self):
        widget = TrainingSetAuditWidget()
        requests = []
        widget.requestDatasetOpenSignal.connect(lambda: requests.append(True))

        widget.no_dataset_action_button.click()

        self.assertEqual(requests, [True])

    def test_loading_state_hides_open_action(self):
        widget = TrainingSetAuditWidget()

        widget.set_loading("train.xyz")

        self.assertIn("train.xyz", widget.no_dataset_state.text())
        self.assertTrue(widget.no_dataset_action_button.isHidden())
        self.assertIn("wait", widget.no_dataset_hint.text().lower())

    def test_display_text_uses_widget_translation_before_ui_construction(self):
        class TranslationProbeWidget(TrainingSetAuditWidget):
            def tr(self, source_text, disambiguation=None, n=-1):
                del disambiguation, n
                return f"translated::{source_text}"

        widget = TranslationProbeWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 1},
            slices=(
                AuditSlice(
                    id="data_quality:net_force_imbalance",
                    title="Non-zero net force (momentum drift)",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.REVIEW,
                    structure_indices=(0,),
                    observed="Observed value remains a domain value.",
                    interpretation="Interpretation remains a domain value.",
                    limit="Limit remains a domain value.",
                ),
            ),
        )

        widget.set_result(result)

        self.assertEqual(widget.header_label.text(), "translated::Dataset Audit")
        self.assertEqual(widget.slice_table.horizontalHeaderItem(0).text(), "translated::Category")
        self.assertEqual(widget.slice_table.item(0, 0).text(), "translated::Likely anomaly")
        self.assertEqual(
            widget.slice_table.item(0, 1).text(),
            "translated::Non-zero net force (momentum drift)",
        )
        self.assertTrue(widget.observed_label.toPlainText().startswith("translated::1 structures"))

    def test_shipped_chinese_catalog_translates_page_owned_audit_text(self):
        catalog = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "NepTrainKit"
            / "translations"
            / "neptrainkit_zh_CN.qm"
        )
        translator = QTranslator(self._app)
        self.assertTrue(translator.load(str(catalog)))
        self._app.installTranslator(translator)
        try:
            widget = TrainingSetAuditWidget()
            self.assertEqual(widget.no_dataset_state.text(), "未加载数据集")
            self.assertEqual(widget.no_dataset_action_button.text(), "打开数据集")
            self.assertIn("数据集展示", widget.no_dataset_hint.text())
            self.assertEqual(widget.header_label.text(), "数据集评估")
            self.assertEqual(widget.slice_table.horizontalHeaderItem(0).text(), "类型")
            self.assertEqual(widget.coverage_stage_title.text(), "覆盖度全景")
            self.assertEqual(widget.rerun_button.text(), "重新检查")
            self.assertEqual(widget.export_report_button.text(), "导出 HTML 报告")
            self.assertEqual(
                [
                    action.text()
                    for action in widget.chart_widget.export_button.menu().actions()
                ],
                ["导出图片…", "导出绘图数据…"],
            )
            self.assertFalse(hasattr(widget, "fact_config_label"))
            self.assertIn("对角线", widget.cooccurrence_hint.text())
            self.assertEqual(
                widget.matrix_selection_label.text(),
                "点击任意格子即可筛选并直接查看对应构型",
            )
            self.assertEqual(
                widget.element_sets_table.horizontalHeaderItem(0).text(),
                "元素集合",
            )
            self.assertEqual(
                widget.target_quantity_rule_check.text(), "最少帧数"
            )
            self.assertEqual(
                widget.analyze_structure_evidence_button.text(), "分析晶相与磁序"
            )
            self.assertEqual(
                QCoreApplication.translate(
                    "TrainingSetAuditWidget",
                    "Analyzing local phases: {completed:,}/{total:,} structures. The chart will update automatically.",
                ),
                "正在分析局域相：{completed:,}/{total:,} 个结构。图表将在完成后自动更新。",
            )
            self.assertEqual(
                QCoreApplication.translate(
                    "TrainingSetAuditWidget",
                    "Structure-level phase labels",
                ),
                "结构级相别",
            )
            energy_plot = {
                "kind": "histogram",
                "id": "label_ranges:energy_per_atom",
                "title": "Energy per atom distribution",
                "x_label": "Energy per atom",
                "y_label": "Structures",
                "series": (
                    {
                        "id": "energy_per_atom",
                        "label": "Energy per atom",
                        "counts": (1, 1),
                        "bin_edges": (-2.0, -1.0, 0.0),
                        "structure_indices": ((0,), (1,)),
                    },
                ),
            }
            result = AuditResult(
                dataset_id="train.xyz",
                generated_at="2026-07-10T08:30:00+00:00",
                inputs={"structure_count": 2},
                dimensions=(
                    AuditDimension(
                        "label_ranges",
                        "Label ranges",
                        AuditStatus.AVAILABLE,
                        plots=(energy_plot,),
                    ),
                ),
                overview_metrics={
                    "structures": 2,
                    "finding_count": 0,
                    "severity_counts": {},
                    "label_counts": {"energy": 2, "force": 0, "virial": 0},
                },
            )
            widget.set_result(result)
            self._select_dimension(widget, "label_ranges")
            self.assertEqual(widget.chart_widget._plot["title"], "单原子能量分布")
            self.assertEqual(widget.chart_widget._plot["x_label"], "单原子能量")
            self.assertEqual(widget.chart_widget._plot["y_label"], "结构数")
            self.assertEqual(
                widget._active_plots[0]["series"][0]["label"], "单原子能量"
            )
            self.assertEqual(energy_plot["title"], "Energy per atom distribution")
            self.assertEqual(energy_plot["x_label"], "Energy per atom")

            chart = AuditChartWidget()
            self.assertEqual(chart.empty_state_text, "没有可用的数值分布")
        finally:
            self._app.removeTranslator(translator)

    def test_local_chemistry_shipped_chinese_catalog_translates_runtime_controls(self):
        catalog = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "NepTrainKit"
            / "translations"
            / "neptrainkit_zh_CN.qm"
        )
        translator = QTranslator(self._app)
        self.assertTrue(translator.load(str(catalog)))
        self._app.installTranslator(translator)
        try:
            widget = TrainingSetAuditWidget()
            widget.set_result(self._local_chemistry_result())
            row = self._select_dimension(widget, "local_chemistry")

            self.assertTrue(widget.dimension_list.item(row).text().startswith("局域环境支持\n"))
            self.assertEqual(widget.local_scope_selector.itemText(0), "角向邻居")
            self.assertEqual(widget.local_scope_selector.itemText(1), "径向邻居")
            self.assertEqual(widget.local_center_label.text(), "中心原子")
            self.assertEqual(widget.plot_selector.itemText(0), "邻居数")
            self.assertEqual(widget.plot_selector.itemText(1), "Fe 邻居比例")
            self.assertEqual(
                widget.analysis_status_label.text(),
                "范围来自当前 NEP 截断半径 · 角向邻居 · 中心元素 Fe。"
                "橙色表示当前数据中样本较少的区间。",
            )
            self.assertEqual(widget.chart_widget._plot["title"], "角向邻居：Fe 邻居数")
            self.assertEqual(widget.chart_widget._plot["y_label"], "局域环境数")
        finally:
            self._app.removeTranslator(translator)

    def test_available_plot_remains_visible_when_there_are_no_findings(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="quiet.xyz",
            generated_at="now",
            inputs={"structure_count": 3},
            dimensions=(
                AuditDimension(
                    "label_ranges",
                    "Label ranges",
                    AuditStatus.AVAILABLE,
                    plots=(self._histogram("label_ranges:energy", "Energy"),),
                ),
            ),
            slices=(),
            overview_metrics={"structures": 3, "finding_count": 0},
        )

        widget.set_result(result)
        self._select_dimension(widget, "label_ranges")

        self.assertEqual(widget.chart_widget.plot_id, "label_ranges:energy")
        self.assertFalse(widget.plot_selector.isVisibleTo(widget))
        self.assertEqual(widget.slice_table.rowCount(), 0)
        self.assertIn("No pre-training data-quality defects detected", widget.findings_empty_label.text())

    def test_partial_reason_and_long_finding_title_remain_available(self):
        widget = TrainingSetAuditWidget()
        result = self._dashboard_result()
        long_title = "High force tail from an intentionally long scientific dataset slice name"
        long_slice = AuditSlice(
            id="label_ranges:long",
            title=long_title,
            dimension_id="label_ranges",
            severity=AuditSeverity.LOW,
            bias_type=AuditBiasType.INFORMATIONAL,
            structure_indices=(0,),
            observed="Observed evidence remains readable.",
            interpretation="Interpretation remains readable.",
            limit="Limit remains readable.",
        )
        result = AuditResult(
            dataset_id=result.dataset_id,
            generated_at=result.generated_at,
            inputs=result.inputs,
            dimensions=result.dimensions,
            slices=result.slices + (long_slice,),
            overview_metrics={**result.overview_metrics, "finding_count": 3},
        )

        widget.set_result(result)
        self._select_dimension(widget, "label_ranges")

        self.assertEqual(
            widget.analysis_status_label.text(),
            "Available on labeled subsets only: force (2/3).",
        )
        self.assertIn(long_title, {topic.title for topic in widget._all_topics})
        self.assertNotIn(
            long_title,
            {
                widget.slice_table.item(row, 1).text()
                for row in range(widget.slice_table.rowCount())
            },
        )

    def test_set_result_populates_slice_table_and_evidence(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 2},
            slices=(
                AuditSlice(
                    id="data_quality:net_force_imbalance",
                    title="Non-zero net force (momentum drift)",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.REVIEW,
                    structure_indices=(0, 1),
                    observed="Two structures have non-zero net force drift.",
                    interpretation="Inspect SCF convergence.",
                    limit="Threshold-based check.",
                ),
                AuditSlice(
                    id="label_ranges:force_high_tail",
                    title="High force tail",
                    dimension_id="label_ranges",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    structure_indices=(0, 1),
                    observed="Two structures are in the force tail.",
                    interpretation="Inspect these structures.",
                    limit="High force is not automatically wrong.",
                ),
            ),
        )

        widget.set_result(result)

        # Quantile force_high_tail false alarm is excluded; genuine net_force_imbalance defect is shown
        self.assertEqual(widget.slice_table.rowCount(), 1)
        self.assertIn("Non-zero net force", widget.slice_table.item(0, 1).text())
        widget.slice_table.selectRow(0)
        self.assertIn("0.05 eV/Å", widget.observed_label.toPlainText())
        self.assertIn("SCF convergence", widget.limit_label.toPlainText())

    def test_send_button_emits_selected_structure_indices(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 3},
            slices=(
                AuditSlice(
                    id="data_quality:net_force_imbalance",
                    title="Non-zero net force (momentum drift)",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.REVIEW,
                    structure_indices=(1, 2),
                    observed="Two structures have non-zero net force drift.",
                    interpretation="Inspect SCF convergence.",
                    limit="Threshold-based check.",
                ),
            ),
        )
        received = []
        widget.selectStructuresSignal.connect(received.append)

        widget.set_result(result)
        widget.slice_table.selectRow(0)
        widget.send_button.click()

        self.assertEqual(received, [[1, 2]])

    def test_detail_dimension_selection_does_not_hide_summary_topics(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 3},
            dimensions=(
                AuditDimension("label_ranges", "Label ranges", AuditStatus.AVAILABLE),
            ),
            slices=(
                AuditSlice(
                    id="data_quality:short_distance",
                    title="Overlapping atoms",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.BLOCKER,
                    structure_indices=(0,),
                    observed="One structure has an overlapping pair.",
                    interpretation="Check collision.",
                    limit="Collision check.",
                ),
                AuditSlice(
                    id="data_quality:net_force_imbalance",
                    title="Non-zero net force (momentum drift)",
                    dimension_id="data_quality",
                    severity=AuditSeverity.MEDIUM,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.REVIEW,
                    structure_indices=(1, 2),
                    observed="Two structures have non-zero net force drift.",
                    interpretation="Inspect SCF convergence.",
                    limit="Threshold-based check.",
                ),
            ),
        )

        widget.set_result(result)
        self._select_dimension(widget, "label_ranges")

        self.assertEqual(widget.slice_table.rowCount(), 2)
        self.assertEqual(len(widget._all_topics), 2)
        self.assertEqual(widget.slice_table.item(0, 0).text(), "Severe error")

    def test_dimension_filter_defaults_to_all_dimensions(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 3},
            dimensions=(
                AuditDimension("composition", "Composition", AuditStatus.AVAILABLE),
                AuditDimension("label_ranges", "Label ranges", AuditStatus.AVAILABLE),
            ),
            slices=(
                AuditSlice(
                    id="data_quality:net_force_imbalance",
                    title="Non-zero net force (momentum drift)",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    finding_kind=AuditFindingKind.REVIEW,
                    structure_indices=(1, 2),
                    observed="Two structures have non-zero net force drift.",
                    interpretation="Inspect SCF convergence.",
                    limit="Threshold-based check.",
                ),
            ),
        )

        widget.set_result(result)

        self.assertEqual(widget.slice_table.rowCount(), 1)
        self.assertEqual(widget.slice_table.item(0, 0).text(), "Likely anomaly")

    def test_data_blocker_is_shown_before_review_signals(self):
        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 3},
            dimensions=(
                AuditDimension("data_quality", "Data quality", AuditStatus.AVAILABLE),
            ),
            slices=(
                AuditSlice(
                    id="data_quality:nonfinite_labels",
                    title="Non-finite label values",
                    dimension_id="data_quality",
                    severity=AuditSeverity.HIGH,
                    bias_type=AuditBiasType.RISK_CONCENTRATION,
                    structure_indices=(2,),
                    observed="One structure contains a non-finite force.",
                    interpretation="Training loss would become non-finite.",
                    limit="Missing labels are not included.",
                    finding_kind=AuditFindingKind.BLOCKER,
                    rule="Present labels must be finite.",
                ),
            ),
            overview_metrics={"structures": 3},
        )

        widget.set_result(result)

        self.assertEqual(widget.slice_table.item(0, 0).text(), "Severe error")
        self.assertFalse(hasattr(widget, "summary_conclusion_label"))
        self.assertIsNone(widget.findChild(QFrame, "auditSummaryPanel"))
        self.assertEqual(widget.metric_structure_value.text(), "3")

    def test_rerun_button_emits_signal(self):
        widget = TrainingSetAuditWidget()
        received = []
        widget.rerunAuditSignal.connect(lambda: received.append("rerun"))

        widget.rerun_button.click()

        self.assertEqual(received, ["rerun"])

    def test_all_audit_charts_share_top_right_export_button_state(self):
        widget = TrainingSetAuditWidget()
        payload = self._histogram("export:test", "Export test")

        for chart in (
            widget.composition_chart,
            widget.chart_widget,
            widget.target_chart,
        ):
            button = chart.export_button
            self.assertFalse(button.isEnabled())
            self.assertEqual(button.text(), "")
            self.assertEqual(button.accessibleName(), "Export current chart")
            chart.set_plot(payload)
            self.assertTrue(button.isEnabled())
            chart.clear()
            self.assertFalse(button.isEnabled())

    def test_current_chart_export_handlers_write_png_and_csv(self):
        from tempfile import TemporaryDirectory

        widget = TrainingSetAuditWidget()
        widget.chart_widget.set_plot(self._histogram("export:test", "Export test"))
        widget.chart_widget.resize(640, 260)

        with TemporaryDirectory() as tmp:
            image_target = Path(tmp) / "chart_without_suffix"
            data_target = Path(tmp) / "data_without_suffix"
            with patch(
                "NepTrainKit.ui.pages.training_set_audit.call_path_dialog",
                side_effect=(str(image_target), str(data_target)),
            ):
                widget._export_chart_image(widget.chart_widget)
                widget._export_chart_data(widget.chart_widget)

            self.assertTrue(image_target.with_suffix(".png").is_file())
            csv_text = data_target.with_suffix(".csv").read_text(
                encoding="utf-8-sig"
            )
            self.assertIn("bin_left", csv_text)
            self.assertIn("export:test", csv_text)

    def test_export_report_writes_html(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        widget = TrainingSetAuditWidget()
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 0},
            slices=(),
        )
        widget.set_result(result)

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "audit.html"
            widget.export_report(target)
            html = target.read_text(encoding="utf-8")

        self.assertIn("Training Set Audit Report", html)
        self.assertIn("Findings describe this dataset only", html)

    def test_composition_view_selector_requires_chemical_sro_for_multi_element_complete_label(self):
        from NepTrainKit.core.audit.result import (
            ChemicalSroInventory,
            MagneticInventory,
            PhaseInventory,
        )

        widget = TrainingSetAuditWidget()
        phase = PhaseInventory(
            schema_version="phase-inventory-v2",
            method_id="adaptive-cna-ordering-v1",
            reference_bank_id="aflow-l12-laves-v1",
            analysis_strategy="all-structures-v1",
            source_structure_count=2,
            analyzed_structure_count=2,
            analyzed_atom_count=32,
            composition_points=(),
        )
        magnetic = MagneticInventory(
            schema_version="magnetic-inventory-v3",
            method_id="spin-order-layer-afm-v3",
            analysis_strategy="all-spin-structures-v1",
            source_structure_count=2,
            analyzed_structure_count=0,
            missing_spin_count=2,
            composition_points=(),
        )
        chem_sro = ChemicalSroInventory(
            schema_version="chemical-sro-inventory-v1",
            method_id="warren-cowley-shell-sro-v1",
            analysis_strategy="all-multi-element-structures-v1",
            source_structure_count=2,
            analyzed_structure_count=2,
            skipped_single_element_count=0,
            composition_points=(),
        )
        # Multi-element dataset with phase + magnetic ready, but chemical_sro_inventory still None
        incomplete = replace(
            self._dashboard_result(),
            inventory=DatasetInventory(2, ("Fe", "Ni"), ()),
            phase_inventory=phase,
            magnetic_inventory=magnetic,
            chemical_sro_inventory=None,
        )
        widget.set_result(incomplete)
        self.assertTrue(widget.analyze_structure_evidence_button.isEnabled())
        self.assertEqual(widget.analyze_structure_evidence_button.text(), "Analyze remaining")

        # Once chemical_sro_inventory is attached, evidence is complete and analyze button hides cleanly
        complete = replace(incomplete, chemical_sro_inventory=chem_sro)
        widget.set_result(complete)
        self.assertFalse(widget.analyze_structure_evidence_button.isEnabled())
        self.assertTrue(widget.analyze_structure_evidence_button.isHidden())
        widget.close()

    def test_review_queue_select_excluded_and_send_topic_to_make_dataset(self):
        widget = TrainingSetAuditWidget()
        sent_to_make = []
        widget.sendToMakeDatasetSignal.connect(
            lambda idxs, title: sent_to_make.append((list(idxs), title))
        )

        short_slice = AuditSlice(
            id="data_quality:short_distance",
            title="Overlapping atoms",
            dimension_id="data_quality",
            severity=AuditSeverity.HIGH,
            bias_type=AuditBiasType.RISK_CONCENTRATION,
            finding_kind=AuditFindingKind.BLOCKER,
            structure_indices=(0, 1),
            observed="Two overlapping structures.",
            interpretation="Inspect overlapping atoms.",
            limit="Minimum distance threshold.",
        )
        drift_slice = AuditSlice(
            id="data_quality:net_force_imbalance",
            title="Non-zero net force (momentum drift)",
            dimension_id="data_quality",
            severity=AuditSeverity.MEDIUM,
            bias_type=AuditBiasType.RISK_CONCENTRATION,
            finding_kind=AuditFindingKind.REVIEW,
            structure_indices=(2,),
            observed="One structure has net force drift.",
            interpretation="Inspect SCF convergence.",
            limit="Threshold-based check.",
        )
        dup_slice = AuditSlice(
            id="data_quality:exact_duplicates",
            title="Repeated geometries",
            dimension_id="data_quality",
            severity=AuditSeverity.HIGH,
            bias_type=AuditBiasType.REDUNDANCY,
            finding_kind=AuditFindingKind.REVIEW,
            structure_indices=(3, 4),
            observed="Two duplicate frames.",
            interpretation="Inspect duplicates.",
            limit="Exact hash match.",
        )
        result = AuditResult(
            dataset_id="train.xyz",
            generated_at="now",
            inputs={"structure_count": 5},
            dimensions=(
                AuditDimension("data_quality", "Data quality", AuditStatus.AVAILABLE),
                AuditDimension("label_ranges", "Label ranges", AuditStatus.AVAILABLE),
            ),
            slices=(short_slice, drift_slice, dup_slice),
            overview_metrics={
                "structures": 5,
                "finding_count": 3,
                "data_quality": {
                    "duplicate_group_count": 1,
                    "duplicate_groups": ((3, 4),),
                    "clean_duplicate_groups": ((3, 4),),
                    "redundant_duplicate_indices": (4,),
                },
            },
        )
        widget.set_result(result)
        self.assertEqual(widget.slice_table.rowCount(), 2)
        self.assertFalse(widget.duplicate_summary_bar.isHidden())

        # Toggle ignore and verify filter pill isolates ignored topic cleanly
        widget.slice_table.selectRow(0)
        topic0 = widget._selected_topic()
        widget.ignore_topic_button.click()
        widget._set_issue_filter("ignored")
        self.assertEqual(widget.slice_table.rowCount(), 1)
        self.assertEqual(widget.slice_table.item(0, 4).text(), "Ignored")
        self.assertEqual(widget.ignore_topic_button.text(), "Restore")

        # Clicking "Send to Make Dataset" emits topic indices and title
        self.assertTrue(widget.send_to_make_dataset_button.isEnabled())
        widget.send_to_make_dataset_button.click()
        self.assertEqual(sent_to_make, [(list(topic0.structure_indices), topic0.title)])
        widget.close()

    def test_target_and_model_renders_live_per_group_error_breakdown(self):
        from types import SimpleNamespace
        import numpy as np
        from NepTrainKit.core.audit.result import AuditScope, AuditScopeKind

        widget = TrainingSetAuditWidget()
        emitted = []
        widget.selectStructuresSignal.connect(emitted.append)

        # Two config types: "surface" (frame 0, 1) with larger error, "bulk" (frame 2) with small error
        s0 = SimpleNamespace(tag="surface", formula="Fe2O")
        s1 = SimpleNamespace(tag="surface", formula="Fe2O")
        s2 = SimpleNamespace(tag="bulk", formula="Fe")

        # Paired rows: [pred..., ref...]
        energy_rows = np.array(
            [
                [-4.90, -5.00],  # 0.10 eV/atom -> 100 meV/atom
                [-4.80, -5.00],  # 0.20 eV/atom -> 200 meV/atom
                [-6.01, -6.00],  # 0.01 eV/atom -> 10 meV/atom
            ],
            dtype=np.float64,
        )
        force_rows = np.array(
            [
                [0.20, 0.0, 0.0, 0.0, 0.0, 0.0],   # sid 0
                [0.40, 0.0, 0.0, 0.0, 0.0, 0.0],   # sid 1
                [0.01, 0.0, 0.0, 0.0, 0.0, 0.0],   # sid 2
            ],
            dtype=np.float64,
        )
        virial_rows = np.array(
            [
                [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )

        def _make_prop(rows, sids, cols):
            return SimpleNamespace(
                cols=cols,
                x_cols=slice(cols, 2 * cols),
                y_cols=slice(0, cols),
                prediction_only=False,
                now_data=rows,
                group_array=SimpleNamespace(now_data=np.asarray(sids, dtype=np.int64)),
            )

        fake_data = SimpleNamespace(
            structure=SimpleNamespace(
                all_data=[s0, s1, s2],
                now_indices=np.array([0, 1, 2], dtype=np.int64),
            ),
            energy=_make_prop(energy_rows, [0, 1, 2], 1),
            force=_make_prop(force_rows, [0, 1, 2], 3),
            virial=_make_prop(virial_rows, [0, 1, 2], 6),
        )

        inventory = DatasetInventory(
            structure_count=3,
            elements=("Fe", "O"),
            composition_points=(
                CompositionPoint((2, 1), (2 / 3, 1 / 3), 2, 2 / 3, (0, 1)),
                CompositionPoint((1, 0), (1.0, 0.0), 1, 1 / 3, (2,)),
            ),
        )
        result = replace(
            self._dashboard_result(),
            inventory=inventory,
            scope=AuditScope(AuditScopeKind.ACTIVE, (0, 1, 2), 3),
        )
        widget.set_result(result)
        # Before attaching ResultData, placeholder text is shown and table stays hidden.
        self.assertTrue(widget.model_error_table.isHidden())
        self.assertIn("No active predictions attached yet", widget.model_empty_label.text())

        # Attaching ResultData populates real per-Config_type error rows sorted worst-first.
        widget.set_distribution_context(data=fake_data)
        self.assertFalse(widget.model_error_table.isHidden())
        self.assertFalse(widget.model_group_selector.isHidden())
        self.assertNotIn("No active predictions attached yet", widget.model_empty_label.text())
        self.assertEqual(widget.model_error_table.rowCount(), 2)
        self.assertEqual(widget.model_error_table.item(0, 0).text(), "surface")
        self.assertEqual(widget.model_error_table.item(0, 1).text(), "2")
        self.assertEqual(widget.model_error_table.item(1, 0).text(), "bulk")

        # Double-clicking worst row selects its constituent structures in Show NEP
        widget._on_model_error_row_activated(0, 0)
        self.assertEqual(emitted, [[0, 1]])

        # Switching grouping to By Composition groups into Fe2O and Fe
        comp_idx = widget.model_group_selector.findData("composition")
        widget.model_group_selector.setCurrentIndex(comp_idx)
        self.assertEqual(widget.model_error_table.rowCount(), 2)
        self.assertIn("Fe", widget.model_error_table.item(0, 0).text())
        widget.close()

    def test_ignore_state_is_scoped_to_scope_and_member_indices(self):
        """Regression for Case A: ignoring a topic must not leak across scope or member changes."""
        from NepTrainKit.core.audit.result import AuditScope, AuditScopeKind

        def _make_res(indices, scope_indices):
            return AuditResult(
                dataset_id="same.xyz",
                generated_at="now",
                inputs={"structure_count": len(scope_indices)},
                scope=AuditScope(AuditScopeKind.ACTIVE, tuple(scope_indices), 10),
                slices=(
                    AuditSlice(
                        id="data_quality:net_force_imbalance",
                        title="Non-zero net force (momentum drift)",
                        dimension_id="data_quality",
                        severity=AuditSeverity.HIGH,
                        bias_type=AuditBiasType.RISK_CONCENTRATION,
                        finding_kind=AuditFindingKind.REVIEW,
                        structure_indices=tuple(indices),
                        observed="Observed.",
                        interpretation="Guidance.",
                        limit="Limit.",
                    ),
                ),
            )

        widget = TrainingSetAuditWidget()
        widget.set_result(_make_res((0, 1), (0, 1, 2, 3)))
        widget.ignore_topic_button.click()
        self.assertEqual(widget.slice_table.item(0, 4).text(), "Ignored")

        # Different scope with different high-force members must NOT inherit Ignored
        widget.set_result(_make_res((5, 6), (4, 5, 6, 7)))
        self.assertEqual(widget.slice_table.item(0, 4).text(), "To review")
        widget.close()

    def test_composition_chart_selection_syncs_table_and_survives_finish_phase_analysis(self):
        """Regression for Case C: chart selection highlights matching table rows and survives phase update."""
        widget = TrainingSetAuditWidget()
        base = self._dashboard_result()
        widget.set_result(base)

        # Select the pure Fe point (index 0) via chart signal -> table highlights that exact row
        widget._on_composition_group_selected([0])
        selected_rows = [
            idx.row() for idx in widget.composition_table.selectionModel().selectedRows()
        ]
        self.assertEqual(len(selected_rows), 1)
        self.assertEqual(
            widget.composition_table.item(selected_rows[0], 0).data(Qt.ItemDataRole.UserRole),
            (0,),
        )

        # Background finish_phase_analysis preserves the chart-selected point instead of resetting
        widget.finish_phase_analysis(base)
        self.assertEqual(widget._selected_composition_indices, [0])
        widget.close()

    def test_target_validation_rejects_invalid_ranges_tokens_and_out_of_range_points(self):
        """Regression for Case D: accept %/％ and reject invalid tokens, min>max, and out-of-range key points."""
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())

        # Valid % and full-width ％ tokens parse cleanly
        widget.target_minimum_spin.setValue(0.0)
        widget.target_maximum_spin.setValue(100.0)
        widget.target_points_edit.setText("0%, 50％")
        widget.apply_target_button.click()
        self.assertEqual(widget.target_table.rowCount(), 2)

        # Invalid token must show explicit error and hide target table
        widget.target_points_edit.setText("50, abc")
        widget.apply_target_button.click()
        self.assertEqual(widget.target_table.rowCount(), 0)
        self.assertIn("Invalid target point", widget.target_result_summary_label.text())

        # Reversed min > max must be rejected
        widget.target_points_edit.setText("50")
        widget.target_minimum_spin.setValue(80.0)
        widget.target_maximum_spin.setValue(20.0)
        widget.apply_target_button.click()
        self.assertEqual(widget.target_table.rowCount(), 0)
        self.assertIn("Invalid range", widget.target_result_summary_label.text())

        # Out-of-range key point must be rejected
        widget.target_minimum_spin.setValue(20.0)
        widget.target_maximum_spin.setValue(60.0)
        widget.target_points_edit.setText("90")
        widget.apply_target_button.click()
        self.assertEqual(widget.target_table.rowCount(), 0)
        self.assertIn("outside the selected range", widget.target_result_summary_label.text())
        widget.close()

    def test_model_error_composition_disambiguates_colliding_two_decimal_ratios(self):
        """Regression for Case E: distinct reduced_counts with identical 2-decimal percentages stay separate."""
        from types import SimpleNamespace
        import numpy as np
        from NepTrainKit.core.audit.result import AuditScope, AuditScopeKind
        from NepTrainKit.ui.views.audit.evidence_renderer import compute_live_model_error_breakdown

        def _make_prop(rows, sids, cols):
            return SimpleNamespace(
                cols=cols,
                x_cols=slice(cols, 2 * cols),
                y_cols=slice(0, cols),
                prediction_only=False,
                now_data=rows,
                group_array=SimpleNamespace(now_data=np.asarray(sids, dtype=np.int64)),
            )

        # Fe2000Ni (99.9500%) vs Fe2001Ni (99.9500%) both round to "Fe 99.95% · Ni 0.05%"
        inv = DatasetInventory(
            structure_count=2,
            elements=("Fe", "Ni"),
            composition_points=(
                CompositionPoint((2000, 1), (2000 / 2001, 1 / 2001), 1, 0.5, (0,)),
                CompositionPoint((2001, 1), (2001 / 2002, 1 / 2002), 1, 0.5, (1,)),
            ),
        )
        fake_data = SimpleNamespace(
            structure=SimpleNamespace(
                all_data=[SimpleNamespace(tag="a", formula="Fe2000Ni"), SimpleNamespace(tag="b", formula="Fe2001Ni")],
                now_indices=np.array([0, 1], dtype=np.int64),
            ),
            energy=_make_prop(np.array([[-4.9, -5.0], [-5.0, -5.0]]), [0, 1], 1),
            force=None,
            virial=None,
        )
        audit_res = SimpleNamespace(
            inventory=inv,
            scope=AuditScope(AuditScopeKind.ACTIVE, (0, 1), 2),
        )
        breakdown = compute_live_model_error_breakdown(fake_data, audit_res, group_by="composition")
        self.assertIsNotNone(breakdown)
        self.assertEqual(len(breakdown["rows"]), 2)
        labels = {row["label"] for row in breakdown["rows"]}
        self.assertEqual(len(labels), 2)
        self.assertTrue(any("Fe2000Ni" in lbl for lbl in labels))
        self.assertTrue(any("Fe2001Ni" in lbl for lbl in labels))

    def test_detached_narrow_window_stacks_overview_and_avoids_overlap(self):
        """Regression for Case G: 840x560 detached window stacks View 0 vertically without clipping."""
        widget = TrainingSetAuditWidget()
        widget.set_result(self._dashboard_result())
        widget.set_detached_state(True)
        widget.resize(840, 560)
        widget.show()
        self._app.processEvents()

        self.assertEqual(
            widget.overview_columns.direction(),
            QBoxLayout.Direction.TopToBottom,
        )
        self.assertLessEqual(
            widget.metric_band.geometry().right(),
            widget.summary_tab.viewport().width(),
        )
        widget.close()

    def test_single_element_overview_uses_config_types_cell_sizes_and_snapshot_chart(self):
        """Pure single-element datasets replace 1x1 composition panels with Config_type + snapshot charts."""
        widget = TrainingSetAuditWidget()
        emitted = []
        widget.selectStructuresSignal.connect(emitted.append)

        inv = DatasetInventory(
            structure_count=4,
            elements=("Fe",),
            composition_points=(
                CompositionPoint(
                    (1,),
                    (1.0,),
                    4,
                    1.0,
                    (0, 1, 2, 3),
                    atom_counts=((16, 3), (54, 1)),
                    config_types=(("BCC_MD", 3), ("Vacancy", 1)),
                    config_type_indices=(("BCC_MD", (0, 1, 2)), ("Vacancy", (3,))),
                ),
            ),
            atom_counts=((16, 3), (54, 1)),
            config_types=(("BCC_MD", 3), ("Vacancy", 1)),
            atom_count_indices=((16, (0, 1, 2)), (54, (3,))),
        )
        res = replace(self._dashboard_result(), inventory=inv)
        widget.set_result(res)

        self.assertFalse(hasattr(widget, "simple_overview"))
        self.assertTrue(widget.coverage_pill_buttons["comp"].isHidden())
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.config_overview_panel)
        self.assertFalse(widget.config_overview_panel.isHidden())
        widget._select_coverage_tab("pair", user_triggered=True)
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.pair_rmin_card)
        widget._select_coverage_tab("profile", user_triggered=True)
        self.assertEqual(widget.metric_dimension_value.text(), "Pure Fe")
        self.assertEqual(widget.config_overview_table.rowCount(), 2)
        self.assertEqual(widget.config_overview_table.item(0, 0).text(), "BCC_MD")

        # Select Config_type row -> emits its exact structure indices
        widget.config_overview_table.selectRow(0)
        widget.view_config_group_button.click()
        self.assertEqual(emitted[-1], [0, 1, 2])

        # Switch profile card to Cell sizes -> emits atom_count_indices
        widget._set_config_overview_mode("atom_count")
        self.assertEqual(widget.config_overview_table.rowCount(), 2)
        widget.config_overview_table.selectRow(1)
        widget.view_config_group_button.click()
        self.assertEqual(emitted[-1], [3])

        # Clicking KPI health action navigates to Quality check in single-level mode
        widget._open_health_overview_target()
        self.assertEqual(widget._active_coverage_tab, "quality")
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.quality_stage_page)
        widget.close()

    def test_single_element_physics_telemetry_dual_scatter_and_linked_spotlight(self):
        """Real pure-element dataset shows E-V + E-|F| scatter plots and linked row spotlighting."""
        import numpy as np
        from NepTrainKit.core.structure import Structure
        from NepTrainKit.core.audit import build_training_set_audit

        def _make_fe(a: float, energy_per_atom: float, fmax: float, cfg: str, mz: float):
            lat = np.diag([a, a, a]).astype(np.float32)
            pos = np.array([[0.0, 0.0, 0.0], [a * 0.5, a * 0.5, a * 0.5]], dtype=np.float32)
            forces = np.array([[fmax, 0.0, 0.0], [-fmax, 0.0, 0.0]], dtype=np.float32)
            spin = np.array([[0.0, 0.0, mz], [0.0, 0.0, mz]], dtype=np.float32)
            props = {
                "species": np.array(["Fe", "Fe"], dtype=str),
                "pos": pos,
                "forces": forces,
                "spin": spin,
            }
            return Structure(
                lat,
                props,
                [],
                {"energy": float(energy_per_atom * 2), "Config_type": cfg, "pbc": "T T T"},
            )

        frames = [
            _make_fe(2.85, -8.30, 0.4, "bcc", 2.2),
            _make_fe(2.90, -8.25, 0.8, "bcc", 2.1),
            _make_fe(2.95, -8.18, 1.2, "bcc", 2.3),
            _make_fe(2.88, -7.45, 4.5, "fcc-lcao", 0.9),
            _make_fe(2.92, -7.40, 3.2, "fcc-lcao", 1.0),
        ]
        res = build_training_set_audit(frames)
        self.assertIsNotNone(res.physics_telemetry)
        self.assertNotIn("physics_telemetry", res.overview_metrics)
        self.assertEqual(len(res.physics_telemetry.indices), 5)

        widget = TrainingSetAuditWidget()
        opened_phase_space = []
        widget.openPhaseSpaceSignal.connect(lambda: opened_phase_space.append(True))
        widget.set_result(res)
        # Single-element overview defaults to Group profile (hiding irrelevant Composition & SRO pills)
        self.assertTrue(widget.coverage_pill_buttons["comp"].isHidden())
        self.assertTrue(widget.coverage_pill_buttons["sro"].isHidden())
        self.assertFalse(widget.coverage_pill_buttons["magnetic"].isHidden())
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.config_overview_panel)
        widget._select_coverage_tab("pair", user_triggered=True)
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.pair_rmin_card)
        self.assertEqual(widget.pair_rmin_chart.plot_id, "data_quality:pair_r_min_hist")
        self.assertFalse(widget.pair_rmin_single_strip.isHidden())
        widget._select_coverage_tab("profile", user_triggered=True)

        # 7+2-column grouped physics profile populated with V/atom, E/atom, |F|max, and |m| for spin datasets
        self.assertEqual(widget.config_overview_table.rowCount(), 2)
        self.assertNotEqual(widget.config_overview_table.item(0, 4).text(), "—")
        self.assertNotEqual(widget.config_overview_table.item(0, 5).text(), "—")
        self.assertNotEqual(widget.config_overview_table.item(0, 6).text(), "—")
        self.assertFalse(widget.config_overview_table.isColumnHidden(7))
        self.assertNotEqual(widget.config_overview_table.item(0, 7).text(), "—")
        self.assertIn("S 100%", widget.metric_context_value.text())

        # One-click jump to Show NEP Phase Space emits openPhaseSpaceSignal
        self.assertFalse(widget.open_phase_space_button.isHidden())
        widget.open_phase_space_button.click()
        self.assertEqual(opened_phase_space, [True])
        widget.close()

    def test_ternary_alloy_enables_ternary_map_and_formula_profile(self):
        """3-element datasets show Element co-occurrence + Gibbs Ternary map + Formula physics profile."""
        import numpy as np
        from NepTrainKit.core.structure import Structure
        from NepTrainKit.core.audit import build_training_set_audit

        def _make_alloy(symbols: list[str], e_atom: float, cfg: str):
            lat = np.diag([4.0, 4.0, 4.0]).astype(np.float32)
            pos = np.array(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 2.0]],
                dtype=np.float32,
            )
            props = {
                "species": np.array(symbols, dtype=str),
                "pos": pos,
                "forces": np.full((4, 3), 0.25, dtype=np.float32),
            }
            return Structure(
                lat,
                props,
                [],
                {"energy": float(e_atom * 4), "Config_type": cfg, "pbc": "T T T"},
            )

        frames = [
            _make_alloy(["Cr", "Cr", "Cr", "Cr"], -9.4, "pure-Cr"),
            _make_alloy(["Fe", "Fe", "Fe", "Fe"], -8.3, "pure-Fe"),
            _make_alloy(["Ni", "Ni", "Ni", "Ni"], -5.5, "pure-Ni"),
            _make_alloy(["Cr", "Fe", "Fe", "Ni"], -8.0, "hea-CrFe2Ni"),
            _make_alloy(["Cr", "Fe", "Fe", "Ni"], -7.9, "hea-CrFe2Ni"),
        ]
        res = build_training_set_audit(frames)

        widget = TrainingSetAuditWidget()
        widget.set_result(res)
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.config_overview_panel)
        widget._select_coverage_tab("comp", user_triggered=True)
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.comp_stage_page)
        self.assertFalse(widget.cooccurrence_panel.isHidden())
        self.assertFalse(widget.composition_card.isHidden())
        self.assertFalse(widget.composition_ternary_toggle.isHidden())
        self.assertTrue(widget.composition_ternary_toggle.isChecked())
        self.assertEqual(widget.composition_chart.plot_id, "inventory:ternary:Cr-Fe-Ni")
        self.assertTrue(widget.composition_1d_controls.isHidden())
        self.assertEqual(widget._config_overview_mode, "formula")

        # Toggle off Ternary -> restores 1D composition controls and stem plot
        widget.composition_ternary_toggle.click()
        self.assertFalse(widget.composition_ternary_toggle.isChecked())
        self.assertFalse(widget.composition_1d_controls.isHidden())
        self.assertNotEqual(widget.composition_chart.plot_id, "inventory:ternary:Cr-Fe-Ni")
        widget.close()

    def test_plan_a_pair_rmin_diagnostics_merged_errors_and_differentiated_ctas(self):
        """Verify Pair r_min closest-frame jump, new MLIP checks, merged raw-vector RMSE, and gap CTAs."""
        from types import SimpleNamespace
        import numpy as np
        from NepTrainKit.core.structure import Structure
        from NepTrainKit.core.audit import build_training_set_audit
        from NepTrainKit.core.io.nep import NepPlotData

        lat = np.diag([4.0, 4.0, 4.0]).astype(np.float64)
        base_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 2.0]])
        frames = []
        e_rows = []
        f_vec_rows = []
        f_norm_rows = []
        f_groups = []
        mf_vec_rows = []
        mf_groups = []
        for k in range(8):
            pos = base_pos.copy()
            if k == 2:
                pos[1] = np.array([1.20, 0.0, 0.0])  # Tight Fe-Ni collision pair
            forces = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, -0.2, 0.0]])
            if k == 0:
                forces += np.array([0.06, 0.0, 0.0])  # Net force imbalance |ΣF| = 0.24 > 0.05
            e_atom = -8.0 if k < 6 else -5.2  # 2.8 eV/atom baseline split on Fe2Ni2
            spin = np.array([[0.0, 0.0, 2.5], [0.0, 0.0, 2.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
            props = {
                "species": np.array(["Fe", "Fe", "Ni", "Ni"], dtype=object),
                "pos": pos,
                "forces": forces,
                "spin": spin,
            }
            if k < 6:
                props["mforce"] = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
            cfg = "bulk" if k < 6 else "shifted_dft"
            frames.append(Structure(lat, props, [], {"energy": float(e_atom * 4), "Config_type": cfg, "pbc": "T T T"}))
            e_err = 0.004 if cfg == "bulk" else 0.040
            e_rows.append([e_atom + e_err, e_atom])
            # Opposite predicted forces for shifted_dft so Norm error is 0 while raw vector RMSE is huge!
            f_pred = forces.copy() if cfg == "bulk" else -forces.copy()
            f_vec_rows.append(np.hstack([f_pred, forces]))
            f_norm_rows.append([float(np.linalg.norm(f_pred)), float(np.linalg.norm(forces))])
            f_groups.append(4)
            if k < 6:
                mf_ref = props["mforce"]
                mf_pred = mf_ref + 0.05
                mf_vec_rows.append(np.hstack([mf_pred, mf_ref]))
                mf_groups.append(4)

        res = build_training_set_audit(frames)
        finding_ids = {s.id for s in res.slices}
        self.assertIn("data_quality:energy_baseline_split", finding_ids)
        self.assertIn("data_quality:net_force_imbalance", finding_ids)
        self.assertIn("data_quality:missing_mforce_on_spin", finding_ids)

        mock_data = SimpleNamespace(
            structure=SimpleNamespace(all_data=frames, now_data=frames, now_indices=np.arange(len(frames))),
            energy=NepPlotData(np.asarray(e_rows), title="energy"),
            force=NepPlotData(np.asarray(f_norm_rows), title="force"),  # Norm mode!
            _force_vector_dataset=NepPlotData(np.vstack(f_vec_rows), group_list=np.asarray(f_groups), title="force"),
            virial=None,
            _spin_force_vector_dataset=NepPlotData(np.vstack(mf_vec_rows), group_list=np.asarray(mf_groups), title="mforce"),
            spin_force=None,
            mforce=None,
        )

        widget = TrainingSetAuditWidget()
        emitted_select = []
        emitted_make = []
        widget.selectStructuresSignal.connect(emitted_select.append)
        widget.sendToMakeDatasetSignal.connect(lambda idxs, lbl: emitted_make.append((idxs, lbl)))
        widget.set_distribution_context(data=mock_data)
        widget.set_result(res)

        # Group profile is default; Pair r_min matrix detects closest contact at frame #2 and jumps on click
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.config_overview_panel)
        widget._select_coverage_tab("pair", user_triggered=True)
        self.assertIs(widget.coverage_stage_stack.currentWidget(), widget.pair_rmin_card)
        self.assertEqual(widget._selected_pair_rmin_frame, 2)
        widget.pair_rmin_inspect_button.click()
        self.assertEqual(emitted_select[-1], [2])
        widget._select_coverage_tab("profile", user_triggered=True)

        # Merged RMSE columns compute RAW vector force RMSE (non-zero despite Norm display!) + Fm RMSE
        self.assertFalse(widget.config_overview_table.isColumnHidden(9))
        self.assertFalse(widget.config_overview_table.isColumnHidden(10))
        self.assertFalse(widget.config_overview_table.isColumnHidden(12))
        widget.config_sort_error_button.setChecked(True)
        # shifted_dft has huge raw vector force RMSE -> sorted to row 0!
        self.assertEqual(widget.config_overview_table.item(0, 0).text(), "shifted_dft")
        self.assertGreater(float(widget.config_overview_table.item(0, 10).text()), 100.0)
        # Send selected profile group to Make Dataset
        widget.config_overview_table.selectRow(0)
        widget.profile_send_make_button.click()
        self.assertEqual(emitted_make[-1][0], [6, 7])
        self.assertEqual(emitted_make[-1][1], "shifted_dft")

        # Tab 1: energy baseline split shows exact gap (not 0.00!) and dirty-data CTA
        widget._select_main_view("issues")
        for r in range(widget.slice_table.rowCount()):
            topic = widget.slice_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            if topic is not None and topic.id == "data_quality:energy_baseline_split":
                widget.slice_table.selectRow(r)
                break
        self.assertIn("2.80 eV/at", widget.observed_label.toPlainText())
        self.assertIn("Inspect", widget.send_button.text())
        widget.close()

    def test_audit_polish_loading_ward_gating_and_formula_phase(self):
        """Long loading path uses basename; Ward hides when 0 calculable & shows KPI+scatter when active; Formula×Phase works."""
        from types import SimpleNamespace
        import numpy as np
        from NepTrainKit.core.audit import build_training_set_audit
        from NepTrainKit.core.io.selection import StructureData
        from NepTrainKit.core.structure import Structure
        from NepTrainKit.ui.views.audit.overview_renderer import _available_coverage_tabs

        widget = TrainingSetAuditWidget()
        try:
            # 1. Long loading path displays short basename cleanly in header + full path in hint
            long_path = "/Users/researcher/Calculations/Very_Long_Project_Folder/Fe_pw/all.xyz"
            widget.set_loading(long_path)
            self.assertEqual(widget.no_dataset_state.text(), "Analyzing all.xyz...")
            self.assertIn(long_path, widget.no_dataset_hint.text())

            # 2. Multi-formula dataset with 0 calculable Ward frames hides Ward pill and enables Formula×Phase
            def _make_cell(a: float, species: list[str], bcc: bool, cfg: str):
                lat = np.diag([a, a, a]).astype(np.float64)
                pos = (
                    np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=np.float64) * a
                    if bcc
                    else np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64) * a
                )
                forces = np.zeros_like(pos)
                forces[0, 0] = 0.2
                forces[1, 0] = -0.2
                return Structure(
                    lat,
                    {"species": np.array(species, dtype=str), "pos": pos, "forces": forces},
                    [],
                    {"energy": -8.0 * len(species), "Config_type": cfg, "pbc": "T T T"},
                )

            structs = [
                _make_cell(2.86, ["Fe", "Fe"], True, "Fe-bcc"),
                _make_cell(3.56, ["Fe", "Fe", "Fe", "Fe"], False, "Fe-fcc"),
                _make_cell(3.58, ["Fe", "Fe", "Fe", "Ni"], False, "Fe3Ni-l12"),
                _make_cell(2.87, ["Fe", "Ni"], True, "FeNi-b2"),
            ]
            holder = SimpleNamespace(structure=StructureData(structs), data_xyz_path="FeNi.xyz")
            res = build_training_set_audit(holder, dataset_id="FeNi.xyz", include_phase_inventory=True)
            widget.set_result(res)

            # Ward pill must be hidden when 0 frames are calculable
            self.assertNotIn("ward", _available_coverage_tabs(widget))
            self.assertTrue(widget.coverage_pill_buttons["ward"].isHidden())

            # Phase evidence omits confidence and exposes Formula × Phase + Config_type × Phase stacked charts + detail table
            widget._select_coverage_tab("phase", user_triggered=True)
            plot_ids = [p["id"] for p in widget._active_plots]
            self.assertEqual(
                plot_ids,
                [
                    "phase_evidence:structure_labels",
                    "phase_evidence:formula_to_phase",
                    "phase_evidence:config_to_phase",
                ],
            )
            self.assertFalse(widget.evidence_detail_panel.isHidden())
            self.assertGreaterEqual(widget.evidence_detail_table.rowCount(), 2)

            # Band 3 exposes Formula × Phase grouping and populates (Formula · Phase) rows
            self.assertFalse(widget.config_mode_buttons["formula_phase"].isHidden())
            widget._set_config_overview_mode("formula_phase")
            row_labels = [
                widget.config_overview_table.item(r, 0).text()
                for r in range(widget.config_overview_table.rowCount())
            ]
            self.assertTrue(any("Fe · BCC" in lbl for lbl in row_labels))
            self.assertTrue(any("Fe · FCC" in lbl for lbl in row_labels))

            # 3. Dataset with valid non-collinear Ward residuals reveals Ward pill, KPI strip, and |r| vs |P| scatter
            from NepTrainKit.core.ward import VIRIAL_ORDER_KEY

            ward_lat = np.diag([2.86, 2.86, 2.86]).astype(np.float64)
            ward_pos = np.array([[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]], dtype=np.float64)
            ward_struct = Structure(
                ward_lat,
                {
                    "species": np.array(["Fe", "Fe"], dtype=str),
                    "pos": ward_pos,
                    "forces": np.zeros((2, 3)),
                    "spin": np.array([[1.0, 0.5, 2.0], [1.0, 0.5, 2.0]]),
                    "mforce": np.array([[0.01, -0.02, 0.005], [0.01, -0.02, 0.005]]),
                },
                [],
                {
                    "energy": -16.0,
                    "virial": np.array([0.1, 0.02, -0.01, 0.0, 0.1, 0.03, 0.01, 0.0, 0.1]),
                    VIRIAL_ORDER_KEY: "row_major",
                    "Config_type": "soc",
                    "pbc": "T T T",
                },
            )
            ward_res = build_training_set_audit([ward_struct, ward_struct], dataset_id="soc.xyz", include_phase_inventory=False)
            widget.set_result(ward_res)
            self.assertIn("ward", _available_coverage_tabs(widget))
            widget._select_coverage_tab("ward", user_triggered=True)
            ward_plot_ids = [p["id"] for p in widget._active_plots]
            self.assertIn("label_ranges:ward_residual", ward_plot_ids)
            self.assertIn("label_ranges:ward_r_vs_p", ward_plot_ids)
            self.assertEqual(widget.ward_kpi_values["calculable"].text(), "2 / 2")
        finally:
            widget.close()

    def test_quality_check_right_panel_shows_quantitative_conflict_table_and_group_selection(self):
        import numpy as np
        from NepTrainKit.core.structure import Structure
        from NepTrainKit.core.audit import build_training_set_audit

        def _make_frame(shift: float, energy: float, fmax: float, tag: str, drift: float = 0.0):
            lat = np.diag([5.0, 5.0, 5.0]).astype(np.float64)
            pos = np.array([[shift, 0.0, 0.0], [2.5 + shift, 2.5, 2.5]], dtype=np.float64)
            forces = np.array([[fmax + drift, 0.0, 0.0], [-fmax, 0.0, 0.0]], dtype=np.float64)
            spin = np.array([[0.0, 0.0, 2.2], [0.0, 0.0, 2.2]], dtype=np.float64)
            return Structure(
                lat,
                {"species": np.array(["Fe", "Fe"]), "pos": pos, "force": forces, "spin": spin},
                [],
                {"pbc": "T T T", "Config_type": tag, "energy": float(energy)},
            )

        frames = [
            _make_frame(0.0, -16.0, 0.1, "bcc"),
            _make_frame(0.0, -16.002, 0.1, "bcc"),
            _make_frame(0.2, -16.0, 0.1, "fcc"),
            _make_frame(0.2, -15.8, 0.9, "fcc-lcao"),
            _make_frame(0.5, -15.9, 0.2, "fcc", drift=0.4),
        ]
        res = build_training_set_audit(frames, dataset_id="conflict_ui.xyz", include_phase_inventory=False)

        widget = TrainingSetAuditWidget()
        emitted = []
        widget.selectStructuresSignal.connect(emitted.append)
        try:
            widget.set_result(res)
            widget._select_coverage_tab("quality", user_triggered=True)

            # Row 0 of slice_table is the label_conflicts BLOCKER with 2 conflict groups (4 frames)
            self.assertFalse(widget.review_stats_bar.isHidden())
            self.assertGreaterEqual(widget.review_stats_flow.count(), 3)
            self.assertFalse(widget.review_detail_container.isHidden())
            self.assertEqual(widget.review_detail_table.rowCount(), 2)
            # Worst conflict group (2, 3) is sorted first with cross-tag Config_type display
            self.assertIn("fcc", widget.review_detail_table.item(0, 1).text())
            self.assertIn("fcc-lcao", widget.review_detail_table.item(0, 1).text())
            self.assertEqual(widget.send_button.text(), "Inspect 4 frames in Dataset Display")
            self.assertTrue(widget.reset_review_selection_button.isHidden())

            # Selecting row 0 narrows selection to that single conflict pair (2, 3)
            widget.review_detail_table.selectRow(0)
            self.assertEqual(widget.send_button.text(), "Inspect 2 frames in Dataset Display")
            self.assertFalse(widget.reset_review_selection_button.isHidden())

            # Double-clicking row 0 emits exactly [2, 3]
            widget._on_review_detail_row_activated(0, 0)
            self.assertEqual(emitted[-1], [2, 3])

            # Reset button restores all 4 frames
            widget.reset_review_selection_button.click()
            self.assertEqual(widget.send_button.text(), "Inspect 4 frames in Dataset Display")
            self.assertTrue(widget.reset_review_selection_button.isHidden())

            # Switching to topic 1 (net_force_imbalance) replaces stats chips cleanly and shows chart + detail
            widget.slice_table.selectRow(1)
            self.assertFalse(widget.review_chart.isHidden())
            self.assertFalse(widget.review_detail_container.isHidden())
            self.assertEqual(widget.review_detail_table.rowCount(), 1)
            self.assertEqual(widget.review_detail_table.item(0, 0).text(), "#4")
        finally:
            widget.close()


class TestTrainingSetAuditPageExports(unittest.TestCase):
    def test_pages_module_resolves_training_set_audit_widget(self):
        self.assertIs(ui_pages.TrainingSetAuditWidget, TrainingSetAuditWidget)

    def test_pages_module_all_contains_main_page_exports(self):
        expected = {
            "MakeDataWidget",
            "SettingsWidget",
            "ShowNepWidget",
            "DataManagerWidget",
            "TrainingSetAuditWidget",
        }

        self.assertTrue(expected.issubset(set(ui_pages.__all__)))

    def test_pages_module_can_be_imported_without_optional_page_dependencies(self):
        module = importlib.import_module("NepTrainKit.ui.pages")

        self.assertIs(module, ui_pages)


if __name__ == "__main__":
    unittest.main()
