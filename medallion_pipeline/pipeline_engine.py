"""
Medallion Architecture Pipeline Engine

Models a Bronze → Silver → Gold data pipeline using pure Python
(Databricks/PySpark-compatible patterns without requiring a live Spark session).
Demonstrates medallion data layering, schema validation, transformation logic,
and lineage tracking for a financial services data platform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class MedallionLayer(Enum):
    BRONZE = "bronze"   # Raw ingestion — schema-on-read
    SILVER = "silver"   # Cleaned, validated, deduplicated
    GOLD = "gold"       # Aggregated, business-ready


class DataQualityStatus(Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class RecordStatus(Enum):
    ACTIVE = "active"
    QUARANTINED = "quarantined"
    DEDUPLICATED = "deduplicated"


@dataclass
class DataRecord:
    """A single record flowing through the medallion pipeline."""

    record_id: str
    source_system: str
    payload: dict[str, Any]
    layer: MedallionLayer = MedallionLayer.BRONZE
    status: RecordStatus = RecordStatus.ACTIVE
    quality_checks: dict[str, bool] = field(default_factory=dict)
    transformations_applied: list[str] = field(default_factory=list)
    lineage: list[str] = field(default_factory=list)

    @property
    def quality_passed(self) -> bool:
        return all(self.quality_checks.values()) if self.quality_checks else True


@dataclass
class SchemaDefinition:
    """Expected schema for a data layer."""

    layer: MedallionLayer
    required_fields: list[str]
    nullable_fields: list[str] = field(default_factory=list)
    numeric_fields: list[str] = field(default_factory=list)
    string_fields: list[str] = field(default_factory=list)


class BronzeIngestionStage:
    """
    Bronze layer: raw ingestion with minimal transformation.
    Accepts records as-is, stamps metadata, detects schema drift.
    """

    def __init__(self, source_name: str) -> None:
        self.source_name = source_name
        self._records: list[DataRecord] = []
        self._ingested_count = 0
        self._drift_events: list[dict] = []

    def ingest(self, raw_records: list[dict]) -> list[DataRecord]:
        """Ingest raw records into bronze layer."""
        ingested: list[DataRecord] = []
        for i, raw in enumerate(raw_records):
            rec = DataRecord(
                record_id=raw.get("id", f"bronze_{self._ingested_count + i}"),
                source_system=self.source_name,
                payload=dict(raw),
                layer=MedallionLayer.BRONZE,
            )
            rec.lineage.append(f"ingested_from:{self.source_name}")
            self._records.append(rec)
            ingested.append(rec)
        self._ingested_count += len(ingested)
        return ingested

    def detect_schema_drift(
        self, records: list[DataRecord], expected_fields: list[str]
    ) -> list[dict]:
        """Detect fields present/missing vs expected schema."""
        events = []
        for rec in records:
            present = set(rec.payload.keys())
            expected = set(expected_fields)
            missing = expected - present
            unexpected = present - expected
            if missing or unexpected:
                event = {
                    "record_id": rec.record_id,
                    "missing_fields": list(missing),
                    "unexpected_fields": list(unexpected),
                }
                events.append(event)
                self._drift_events.append(event)
        return events

    @property
    def record_count(self) -> int:
        return len(self._records)


class SilverTransformationStage:
    """
    Silver layer: cleaning, validation, deduplication.
    Applies field-level quality checks, null removal, type coercion.
    """

    def __init__(self) -> None:
        self._processed: list[DataRecord] = []
        self._quarantined: list[DataRecord] = []

    def transform(
        self,
        bronze_records: list[DataRecord],
        schema: SchemaDefinition,
    ) -> list[DataRecord]:
        """Promote bronze records to silver after cleaning and validation."""
        silver: list[DataRecord] = []
        for rec in bronze_records:
            transformed = self._apply_silver_transforms(rec, schema)
            if transformed.status == RecordStatus.QUARANTINED:
                self._quarantined.append(transformed)
            else:
                transformed.layer = MedallionLayer.SILVER
                self._processed.append(transformed)
                silver.append(transformed)
        return silver

    def _apply_silver_transforms(
        self, rec: DataRecord, schema: SchemaDefinition
    ) -> DataRecord:
        """Apply cleaning and validation to a single record."""
        # Required field check
        for field_name in schema.required_fields:
            value = rec.payload.get(field_name)
            rec.quality_checks[f"required_{field_name}"] = (
                value is not None and value != ""
            )

        # Numeric type coercion
        for field_name in schema.numeric_fields:
            if field_name in rec.payload:
                try:
                    rec.payload[field_name] = float(rec.payload[field_name])
                    rec.quality_checks[f"numeric_{field_name}"] = True
                except (ValueError, TypeError):
                    rec.quality_checks[f"numeric_{field_name}"] = False

        # Quarantine if any required check failed
        if not rec.quality_passed:
            rec.status = RecordStatus.QUARANTINED
        else:
            rec.transformations_applied.append("silver_clean")
            rec.lineage.append("silver_transform")

        return rec

    def deduplicate(
        self, records: list[DataRecord], dedup_key: str
    ) -> list[DataRecord]:
        """Remove duplicate records by a key field, keeping the last."""
        seen: dict[Any, DataRecord] = {}
        for rec in records:
            key = rec.payload.get(dedup_key)
            if key is not None:
                if key in seen:
                    seen[key].status = RecordStatus.DEDUPLICATED
                seen[key] = rec
        unique = [r for r in records if r.status != RecordStatus.DEDUPLICATED]
        for rec in unique:
            rec.transformations_applied.append("deduplication")
        return unique

    @property
    def quarantine_count(self) -> int:
        return len(self._quarantined)


class GoldAggregationStage:
    """
    Gold layer: business-ready aggregations for analytics.
    Computes financial metrics, period summaries, and KPI calculations.
    """

    def __init__(self) -> None:
        self._gold_records: list[dict] = []

    def aggregate_by_field(
        self,
        silver_records: list[DataRecord],
        group_field: str,
        metric_field: str,
        metric: str = "sum",
    ) -> list[dict]:
        """
        Aggregate silver records into gold-layer summary rows.
        Supports: sum, count, avg, min, max.
        """
        groups: dict[Any, list[float]] = {}
        for rec in silver_records:
            if rec.layer != MedallionLayer.SILVER:
                continue
            key = rec.payload.get(group_field, "unknown")
            value = rec.payload.get(metric_field)
            if value is not None:
                try:
                    groups.setdefault(key, []).append(float(value))
                except (ValueError, TypeError):
                    pass

        results = []
        for group_val, values in groups.items():
            if metric == "sum":
                computed = sum(values)
            elif metric == "count":
                computed = len(values)
            elif metric == "avg":
                computed = sum(values) / len(values) if values else 0.0
            elif metric == "min":
                computed = min(values)
            elif metric == "max":
                computed = max(values)
            else:
                computed = sum(values)

            gold_row = {
                group_field: group_val,
                f"{metric_field}_{metric}": round(computed, 4),
                "record_count": len(values),
                "layer": MedallionLayer.GOLD.value,
            }
            self._gold_records.append(gold_row)
            results.append(gold_row)

        return results

    def compute_portfolio_summary(
        self, silver_records: list[DataRecord], value_field: str = "trade_value"
    ) -> dict:
        """Financial services-specific: compute portfolio-level summary."""
        values = []
        for rec in silver_records:
            if rec.layer == MedallionLayer.SILVER and rec.status == RecordStatus.ACTIVE:
                v = rec.payload.get(value_field)
                if v is not None:
                    try:
                        values.append(float(v))
                    except (ValueError, TypeError):
                        pass

        if not values:
            return {"total_value": 0.0, "count": 0, "avg_value": 0.0}

        return {
            "total_value": round(sum(values), 4),
            "count": len(values),
            "avg_value": round(sum(values) / len(values), 4),
            "min_value": round(min(values), 4),
            "max_value": round(max(values), 4),
        }

    @property
    def gold_row_count(self) -> int:
        return len(self._gold_records)


class MedallionPipeline:
    """
    End-to-end medallion pipeline orchestrator.
    Coordinates Bronze → Silver → Gold promotion with lineage tracking.
    """

    def __init__(self, source_name: str) -> None:
        self.bronze = BronzeIngestionStage(source_name)
        self.silver = SilverTransformationStage()
        self.gold = GoldAggregationStage()
        self._run_stats: dict[str, int] = {}

    def run(
        self,
        raw_records: list[dict],
        schema: SchemaDefinition,
        dedup_key: Optional[str] = None,
        gold_group_field: Optional[str] = None,
        gold_metric_field: Optional[str] = None,
    ) -> dict:
        """Full pipeline run from raw data to gold aggregations."""
        # Bronze
        bronze_recs = self.bronze.ingest(raw_records)

        # Silver
        silver_recs = self.silver.transform(bronze_recs, schema)
        if dedup_key:
            silver_recs = self.silver.deduplicate(silver_recs, dedup_key)

        # Gold
        gold_rows = []
        if gold_group_field and gold_metric_field:
            gold_rows = self.gold.aggregate_by_field(
                silver_recs, gold_group_field, gold_metric_field
            )

        self._run_stats = {
            "bronze_ingested": self.bronze.record_count,
            "silver_processed": len(silver_recs),
            "silver_quarantined": self.silver.quarantine_count,
            "gold_rows": len(gold_rows),
        }

        return {
            "bronze_records": bronze_recs,
            "silver_records": silver_recs,
            "gold_rows": gold_rows,
            "stats": self._run_stats,
        }

    @property
    def run_stats(self) -> dict:
        return self._run_stats
