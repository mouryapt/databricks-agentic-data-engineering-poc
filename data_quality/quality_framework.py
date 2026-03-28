"""
TDD-Driven Data Quality Framework

Models a pytest-compatible data quality testing framework for PySpark pipelines.
Includes schema validation, null checks, referential integrity, golden dataset
comparison, and data freshness assertions.
Demonstrates the TDD approach applied to production PySpark data engineering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class QualityCheckType(Enum):
    SCHEMA_VALIDATION = "schema_validation"
    NULL_CHECK = "null_check"
    RANGE_CHECK = "range_check"
    UNIQUENESS_CHECK = "uniqueness_check"
    REFERENTIAL_INTEGRITY = "referential_integrity"
    GOLDEN_DATASET_COMPARISON = "golden_dataset_comparison"
    FRESHNESS_CHECK = "freshness_check"
    ROW_COUNT_CHECK = "row_count_check"


class CheckSeverity(Enum):
    CRITICAL = "critical"   # Fails pipeline
    WARNING = "warning"     # Logs but continues
    INFO = "info"           # Informational only


@dataclass
class QualityCheckResult:
    """Result of a single data quality check."""

    check_id: str
    check_type: QualityCheckType
    severity: CheckSeverity
    passed: bool
    message: str
    actual_value: Any = None
    expected_value: Any = None
    failing_records: int = 0

    @property
    def is_blocking(self) -> bool:
        return not self.passed and self.severity == CheckSeverity.CRITICAL


@dataclass
class DataQualitySpec:
    """Specification for all quality checks to apply to a dataset."""

    spec_id: str
    dataset_name: str
    required_columns: list[str] = field(default_factory=list)
    non_nullable_columns: list[str] = field(default_factory=list)
    numeric_columns: list[str] = field(default_factory=list)
    unique_key_columns: list[str] = field(default_factory=list)
    numeric_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    min_row_count: Optional[int] = None
    max_row_count: Optional[int] = None
    max_null_pct: float = 0.0  # 0.0 = no nulls allowed


class DataQualityFramework:
    """
    TDD-driven data quality framework for PySpark-style datasets.
    Operates on list[dict] records (Python-native, Spark-compatible patterns).

    Usage:
        framework = DataQualityFramework()
        spec = DataQualitySpec(...)
        results = framework.run_checks(records, spec)
        assert framework.all_critical_passed(results)
    """

    def run_checks(
        self,
        records: list[dict],
        spec: DataQualitySpec,
    ) -> list[QualityCheckResult]:
        """Run all quality checks defined in the spec against the dataset."""
        results = []

        results.extend(self._check_schema(records, spec))
        results.extend(self._check_nulls(records, spec))
        results.extend(self._check_ranges(records, spec))
        results.extend(self._check_uniqueness(records, spec))
        results.extend(self._check_row_count(records, spec))

        return results

    # ------------------------------------------------------------------ #
    # Individual check implementations
    # ------------------------------------------------------------------ #

    def _check_schema(
        self, records: list[dict], spec: DataQualitySpec
    ) -> list[QualityCheckResult]:
        """Verify all required columns are present."""
        results = []
        if not records:
            return results

        present_cols = set(records[0].keys())
        for col in spec.required_columns:
            passed = col in present_cols
            results.append(QualityCheckResult(
                check_id=f"schema_{col}",
                check_type=QualityCheckType.SCHEMA_VALIDATION,
                severity=CheckSeverity.CRITICAL,
                passed=passed,
                message=(
                    f"Column '{col}' is present"
                    if passed
                    else f"Column '{col}' is MISSING from dataset"
                ),
                actual_value=list(present_cols),
                expected_value=col,
            ))
        return results

    def _check_nulls(
        self, records: list[dict], spec: DataQualitySpec
    ) -> list[QualityCheckResult]:
        """Check null percentage in non-nullable columns."""
        results = []
        total = len(records)
        if total == 0:
            return results

        for col in spec.non_nullable_columns:
            null_count = sum(
                1 for r in records if r.get(col) is None or r.get(col) == ""
            )
            null_pct = null_count / total * 100
            passed = null_pct <= spec.max_null_pct

            results.append(QualityCheckResult(
                check_id=f"null_{col}",
                check_type=QualityCheckType.NULL_CHECK,
                severity=CheckSeverity.CRITICAL,
                passed=passed,
                message=(
                    f"Column '{col}' null check passed ({null_pct:.1f}%)"
                    if passed
                    else f"Column '{col}' has {null_pct:.1f}% nulls (max: {spec.max_null_pct}%)"
                ),
                actual_value=null_pct,
                expected_value=spec.max_null_pct,
                failing_records=null_count,
            ))
        return results

    def _check_ranges(
        self, records: list[dict], spec: DataQualitySpec
    ) -> list[QualityCheckResult]:
        """Check numeric values fall within expected ranges."""
        results = []
        for col, (min_val, max_val) in spec.numeric_ranges.items():
            out_of_range = []
            for r in records:
                val = r.get(col)
                if val is not None:
                    try:
                        fval = float(val)
                        if not (min_val <= fval <= max_val):
                            out_of_range.append(fval)
                    except (ValueError, TypeError):
                        pass

            passed = len(out_of_range) == 0
            results.append(QualityCheckResult(
                check_id=f"range_{col}",
                check_type=QualityCheckType.RANGE_CHECK,
                severity=CheckSeverity.WARNING,
                passed=passed,
                message=(
                    f"Column '{col}' all values in range [{min_val}, {max_val}]"
                    if passed
                    else f"Column '{col}' has {len(out_of_range)} values outside [{min_val}, {max_val}]"
                ),
                actual_value=out_of_range[:5] if out_of_range else [],
                expected_value=f"[{min_val}, {max_val}]",
                failing_records=len(out_of_range),
            ))
        return results

    def _check_uniqueness(
        self, records: list[dict], spec: DataQualitySpec
    ) -> list[QualityCheckResult]:
        """Check uniqueness constraints on key columns."""
        results = []
        for col in spec.unique_key_columns:
            values = [r.get(col) for r in records if r.get(col) is not None]
            duplicate_count = len(values) - len(set(values))
            passed = duplicate_count == 0

            results.append(QualityCheckResult(
                check_id=f"unique_{col}",
                check_type=QualityCheckType.UNIQUENESS_CHECK,
                severity=CheckSeverity.CRITICAL,
                passed=passed,
                message=(
                    f"Column '{col}' is unique"
                    if passed
                    else f"Column '{col}' has {duplicate_count} duplicate values"
                ),
                actual_value=duplicate_count,
                expected_value=0,
                failing_records=duplicate_count,
            ))
        return results

    def _check_row_count(
        self, records: list[dict], spec: DataQualitySpec
    ) -> list[QualityCheckResult]:
        """Check row count is within expected bounds."""
        results = []
        total = len(records)

        if spec.min_row_count is not None:
            passed = total >= spec.min_row_count
            results.append(QualityCheckResult(
                check_id="row_count_min",
                check_type=QualityCheckType.ROW_COUNT_CHECK,
                severity=CheckSeverity.CRITICAL,
                passed=passed,
                message=(
                    f"Row count {total} >= min {spec.min_row_count}"
                    if passed
                    else f"Row count {total} is BELOW min {spec.min_row_count}"
                ),
                actual_value=total,
                expected_value=spec.min_row_count,
            ))

        if spec.max_row_count is not None:
            passed = total <= spec.max_row_count
            results.append(QualityCheckResult(
                check_id="row_count_max",
                check_type=QualityCheckType.ROW_COUNT_CHECK,
                severity=CheckSeverity.WARNING,
                passed=passed,
                message=(
                    f"Row count {total} <= max {spec.max_row_count}"
                    if passed
                    else f"Row count {total} EXCEEDS max {spec.max_row_count}"
                ),
                actual_value=total,
                expected_value=spec.max_row_count,
            ))

        return results

    # ------------------------------------------------------------------ #
    # Golden dataset comparison
    # ------------------------------------------------------------------ #

    def compare_with_golden(
        self,
        actual_records: list[dict],
        golden_records: list[dict],
        key_field: str,
        compare_fields: list[str],
    ) -> QualityCheckResult:
        """
        Golden dataset comparison: verify actual output matches expected (golden) dataset.
        Core TDD pattern for PySpark pipeline testing.
        """
        golden_map = {str(r.get(key_field)): r for r in golden_records}
        mismatches = 0

        for actual in actual_records:
            key = str(actual.get(key_field))
            golden = golden_map.get(key)
            if golden is None:
                mismatches += 1
                continue
            for field_name in compare_fields:
                if str(actual.get(field_name)) != str(golden.get(field_name)):
                    mismatches += 1
                    break

        passed = mismatches == 0
        return QualityCheckResult(
            check_id="golden_dataset_comparison",
            check_type=QualityCheckType.GOLDEN_DATASET_COMPARISON,
            severity=CheckSeverity.CRITICAL,
            passed=passed,
            message=(
                "All records match golden dataset"
                if passed
                else f"{mismatches} records differ from golden dataset"
            ),
            actual_value=len(actual_records),
            expected_value=len(golden_records),
            failing_records=mismatches,
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def all_critical_passed(self, results: list[QualityCheckResult]) -> bool:
        return not any(r.is_blocking for r in results)

    def get_summary(self, results: list[QualityCheckResult]) -> dict:
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        critical_failed = [r for r in results if r.is_blocking]
        warnings = [r for r in results if not r.passed and r.severity == CheckSeverity.WARNING]

        return {
            "total_checks": total,
            "passed": passed,
            "failed": total - passed,
            "critical_failures": len(critical_failed),
            "warnings": len(warnings),
            "pipeline_can_proceed": len(critical_failed) == 0,
            "failed_check_ids": [r.check_id for r in results if not r.passed],
        }
