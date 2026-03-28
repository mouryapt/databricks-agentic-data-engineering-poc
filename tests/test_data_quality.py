"""Tests for TDD-Driven Data Quality Framework."""

import pytest

from data_quality.quality_framework import (
    CheckSeverity,
    DataQualityFramework,
    DataQualitySpec,
    QualityCheckResult,
    QualityCheckType,
)


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #

def make_spec(
    required: list[str] | None = None,
    non_nullable: list[str] | None = None,
    numeric: list[str] | None = None,
    unique_keys: list[str] | None = None,
    ranges: dict | None = None,
    min_rows: int | None = None,
    max_rows: int | None = None,
    max_null_pct: float = 0.0,
) -> DataQualitySpec:
    return DataQualitySpec(
        spec_id="test-spec",
        dataset_name="trades",
        required_columns=required or [],
        non_nullable_columns=non_nullable or [],
        numeric_columns=numeric or [],
        unique_key_columns=unique_keys or [],
        numeric_ranges=ranges or {},
        min_row_count=min_rows,
        max_row_count=max_rows,
        max_null_pct=max_null_pct,
    )


def valid_records(count: int = 3) -> list[dict]:
    return [
        {
            "trade_id": f"T{i:03d}",
            "instrument": f"EQ_{i}",
            "trade_value": 1000.0 * i,
            "desk": "equities",
        }
        for i in range(1, count + 1)
    ]


# ------------------------------------------------------------------ #
# Schema validation
# ------------------------------------------------------------------ #

class TestSchemaValidation:
    def test_required_columns_all_present(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["trade_id", "instrument"])
        results = dq.run_checks(valid_records(), spec)
        schema_results = [r for r in results if r.check_type == QualityCheckType.SCHEMA_VALIDATION]
        assert all(r.passed for r in schema_results)

    def test_missing_required_column_fails(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["trade_id", "missing_col"])
        records = [{"trade_id": "T001"}]
        results = dq.run_checks(records, spec)
        schema_results = [r for r in results if r.check_type == QualityCheckType.SCHEMA_VALIDATION]
        failed = [r for r in schema_results if not r.passed]
        assert len(failed) == 1
        assert failed[0].check_id == "schema_missing_col"

    def test_missing_column_is_critical(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["missing"])
        results = dq.run_checks([{"trade_id": "T001"}], spec)
        schema_fails = [r for r in results if not r.passed and r.check_type == QualityCheckType.SCHEMA_VALIDATION]
        assert all(r.severity == CheckSeverity.CRITICAL for r in schema_fails)

    def test_empty_records_no_schema_checks(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["trade_id"])
        results = dq.run_checks([], spec)
        schema_results = [r for r in results if r.check_type == QualityCheckType.SCHEMA_VALIDATION]
        assert len(schema_results) == 0


# ------------------------------------------------------------------ #
# Null checks
# ------------------------------------------------------------------ #

class TestNullChecks:
    def test_non_nullable_column_all_present_passes(self):
        dq = DataQualityFramework()
        spec = make_spec(non_nullable=["trade_id"])
        results = dq.run_checks(valid_records(), spec)
        null_results = [r for r in results if r.check_type == QualityCheckType.NULL_CHECK]
        assert all(r.passed for r in null_results)

    def test_null_in_non_nullable_column_fails(self):
        dq = DataQualityFramework()
        spec = make_spec(non_nullable=["trade_id"])
        records = [{"trade_id": None, "instrument": "EQ_1"}]
        results = dq.run_checks(records, spec)
        null_results = [r for r in results if r.check_type == QualityCheckType.NULL_CHECK]
        assert any(not r.passed for r in null_results)

    def test_null_pct_calculated_correctly(self):
        dq = DataQualityFramework()
        spec = make_spec(non_nullable=["trade_id"])
        records = [
            {"trade_id": "T001"},
            {"trade_id": None},
            {"trade_id": "T003"},
            {"trade_id": None},
        ]
        results = dq.run_checks(records, spec)
        null_result = next(r for r in results if r.check_id == "null_trade_id")
        assert null_result.actual_value == 50.0

    def test_null_within_tolerance_passes(self):
        dq = DataQualityFramework()
        spec = make_spec(non_nullable=["trade_id"], max_null_pct=50.0)
        records = [{"trade_id": "T001"}, {"trade_id": None}]
        results = dq.run_checks(records, spec)
        null_result = next(r for r in results if r.check_id == "null_trade_id")
        assert null_result.passed

    def test_failing_records_count_in_result(self):
        dq = DataQualityFramework()
        spec = make_spec(non_nullable=["trade_id"])
        records = [{"trade_id": None}, {"trade_id": None}, {"trade_id": "T003"}]
        results = dq.run_checks(records, spec)
        null_result = next(r for r in results if r.check_id == "null_trade_id")
        assert null_result.failing_records == 2


# ------------------------------------------------------------------ #
# Range checks
# ------------------------------------------------------------------ #

class TestRangeChecks:
    def test_values_in_range_pass(self):
        dq = DataQualityFramework()
        spec = make_spec(ranges={"trade_value": (0.0, 10000.0)})
        results = dq.run_checks(valid_records(3), spec)
        range_results = [r for r in results if r.check_type == QualityCheckType.RANGE_CHECK]
        assert all(r.passed for r in range_results)

    def test_value_out_of_range_warns(self):
        dq = DataQualityFramework()
        spec = make_spec(ranges={"trade_value": (0.0, 500.0)})
        results = dq.run_checks(valid_records(3), spec)
        range_results = [r for r in results if r.check_type == QualityCheckType.RANGE_CHECK]
        assert any(not r.passed for r in range_results)

    def test_out_of_range_is_warning_not_critical(self):
        dq = DataQualityFramework()
        spec = make_spec(ranges={"trade_value": (0.0, 100.0)})
        results = dq.run_checks(valid_records(3), spec)
        range_results = [r for r in results if not r.passed and r.check_type == QualityCheckType.RANGE_CHECK]
        assert all(r.severity == CheckSeverity.WARNING for r in range_results)


# ------------------------------------------------------------------ #
# Uniqueness checks
# ------------------------------------------------------------------ #

class TestUniquenessChecks:
    def test_unique_keys_pass(self):
        dq = DataQualityFramework()
        spec = make_spec(unique_keys=["trade_id"])
        results = dq.run_checks(valid_records(3), spec)
        unique_results = [r for r in results if r.check_type == QualityCheckType.UNIQUENESS_CHECK]
        assert all(r.passed for r in unique_results)

    def test_duplicate_keys_fail(self):
        dq = DataQualityFramework()
        spec = make_spec(unique_keys=["trade_id"])
        records = [
            {"trade_id": "T001", "instrument": "EQ_1"},
            {"trade_id": "T001", "instrument": "EQ_2"},
        ]
        results = dq.run_checks(records, spec)
        unique_results = [r for r in results if r.check_type == QualityCheckType.UNIQUENESS_CHECK]
        assert any(not r.passed for r in unique_results)

    def test_duplicate_count_in_result(self):
        dq = DataQualityFramework()
        spec = make_spec(unique_keys=["trade_id"])
        records = [{"trade_id": "T001"}, {"trade_id": "T001"}, {"trade_id": "T001"}]
        results = dq.run_checks(records, spec)
        unique_result = next(r for r in results if r.check_id == "unique_trade_id")
        assert unique_result.failing_records == 2

    def test_uniqueness_failure_is_critical(self):
        dq = DataQualityFramework()
        spec = make_spec(unique_keys=["trade_id"])
        records = [{"trade_id": "T001"}, {"trade_id": "T001"}]
        results = dq.run_checks(records, spec)
        unique_results = [r for r in results if not r.passed and r.check_type == QualityCheckType.UNIQUENESS_CHECK]
        assert all(r.severity == CheckSeverity.CRITICAL for r in unique_results)


# ------------------------------------------------------------------ #
# Row count checks
# ------------------------------------------------------------------ #

class TestRowCountChecks:
    def test_row_count_above_min_passes(self):
        dq = DataQualityFramework()
        spec = make_spec(min_rows=2)
        results = dq.run_checks(valid_records(3), spec)
        count_result = next(r for r in results if r.check_id == "row_count_min")
        assert count_result.passed

    def test_row_count_below_min_fails(self):
        dq = DataQualityFramework()
        spec = make_spec(min_rows=5)
        results = dq.run_checks(valid_records(3), spec)
        count_result = next(r for r in results if r.check_id == "row_count_min")
        assert not count_result.passed

    def test_row_count_below_max_passes(self):
        dq = DataQualityFramework()
        spec = make_spec(max_rows=10)
        results = dq.run_checks(valid_records(3), spec)
        count_result = next(r for r in results if r.check_id == "row_count_max")
        assert count_result.passed


# ------------------------------------------------------------------ #
# Golden dataset comparison
# ------------------------------------------------------------------ #

class TestGoldenDataset:
    def test_matching_records_pass(self):
        dq = DataQualityFramework()
        actual = [{"id": "T001", "value": "100"}, {"id": "T002", "value": "200"}]
        golden = [{"id": "T001", "value": "100"}, {"id": "T002", "value": "200"}]
        result = dq.compare_with_golden(actual, golden, "id", ["value"])
        assert result.passed

    def test_mismatched_value_fails(self):
        dq = DataQualityFramework()
        actual = [{"id": "T001", "value": "999"}]
        golden = [{"id": "T001", "value": "100"}]
        result = dq.compare_with_golden(actual, golden, "id", ["value"])
        assert not result.passed
        assert result.failing_records == 1

    def test_missing_key_in_golden_fails(self):
        dq = DataQualityFramework()
        actual = [{"id": "T001", "value": "100"}, {"id": "T999", "value": "200"}]
        golden = [{"id": "T001", "value": "100"}]
        result = dq.compare_with_golden(actual, golden, "id", ["value"])
        assert not result.passed

    def test_golden_comparison_is_critical(self):
        dq = DataQualityFramework()
        actual = [{"id": "T001", "value": "wrong"}]
        golden = [{"id": "T001", "value": "correct"}]
        result = dq.compare_with_golden(actual, golden, "id", ["value"])
        assert result.severity == CheckSeverity.CRITICAL


# ------------------------------------------------------------------ #
# Summary and helpers
# ------------------------------------------------------------------ #

class TestSummaryAndHelpers:
    def test_all_critical_passed_true_when_all_pass(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["trade_id"])
        results = dq.run_checks(valid_records(2), spec)
        assert dq.all_critical_passed(results)

    def test_all_critical_passed_false_when_critical_fails(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["missing_col"])
        results = dq.run_checks([{"trade_id": "T001"}], spec)
        assert not dq.all_critical_passed(results)

    def test_summary_structure(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["trade_id"])
        results = dq.run_checks(valid_records(2), spec)
        summary = dq.get_summary(results)
        assert "total_checks" in summary
        assert "passed" in summary
        assert "critical_failures" in summary
        assert "pipeline_can_proceed" in summary

    def test_summary_pipeline_can_proceed_true(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["trade_id"])
        results = dq.run_checks(valid_records(2), spec)
        summary = dq.get_summary(results)
        assert summary["pipeline_can_proceed"] is True

    def test_summary_pipeline_cannot_proceed_on_critical_fail(self):
        dq = DataQualityFramework()
        spec = make_spec(required=["missing_col"])
        results = dq.run_checks([{"trade_id": "T001"}], spec)
        summary = dq.get_summary(results)
        assert summary["pipeline_can_proceed"] is False

    def test_is_blocking_property(self):
        result = QualityCheckResult(
            check_id="test",
            check_type=QualityCheckType.NULL_CHECK,
            severity=CheckSeverity.CRITICAL,
            passed=False,
            message="fail",
        )
        assert result.is_blocking

    def test_not_blocking_when_warning(self):
        result = QualityCheckResult(
            check_id="test",
            check_type=QualityCheckType.RANGE_CHECK,
            severity=CheckSeverity.WARNING,
            passed=False,
            message="warn",
        )
        assert not result.is_blocking
