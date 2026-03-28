"""Tests for Medallion Architecture Pipeline Engine."""

import pytest

from medallion_pipeline.pipeline_engine import (
    BronzeIngestionStage,
    DataRecord,
    GoldAggregationStage,
    MedallionLayer,
    MedallionPipeline,
    RecordStatus,
    SchemaDefinition,
    SilverTransformationStage,
)


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #

def trade_schema() -> SchemaDefinition:
    return SchemaDefinition(
        layer=MedallionLayer.SILVER,
        required_fields=["trade_id", "instrument", "trade_value"],
        nullable_fields=["notes"],
        numeric_fields=["trade_value"],
        string_fields=["instrument"],
    )


def sample_raw_trades(count: int = 5) -> list[dict]:
    return [
        {
            "id": f"T{i:03d}",
            "trade_id": f"T{i:03d}",
            "instrument": f"EQUITY_{i}",
            "trade_value": str(1000.0 * i),
            "desk": "equities",
        }
        for i in range(1, count + 1)
    ]


# ------------------------------------------------------------------ #
# Bronze ingestion
# ------------------------------------------------------------------ #

class TestBronzeIngestion:
    def test_ingest_records(self):
        bronze = BronzeIngestionStage("trade_system")
        records = bronze.ingest(sample_raw_trades(3))
        assert len(records) == 3

    def test_records_assigned_bronze_layer(self):
        bronze = BronzeIngestionStage("trade_system")
        records = bronze.ingest(sample_raw_trades(2))
        for rec in records:
            assert rec.layer == MedallionLayer.BRONZE

    def test_record_lineage_stamped(self):
        bronze = BronzeIngestionStage("trade_system")
        records = bronze.ingest(sample_raw_trades(1))
        assert any("ingested_from:trade_system" in l for l in records[0].lineage)

    def test_record_count_tracks_total(self):
        bronze = BronzeIngestionStage("trade_system")
        bronze.ingest(sample_raw_trades(3))
        bronze.ingest(sample_raw_trades(2))
        assert bronze.record_count == 5

    def test_detect_schema_drift_missing_field(self):
        bronze = BronzeIngestionStage("trade_system")
        records = bronze.ingest([{"id": "T001", "trade_id": "T001"}])
        events = bronze.detect_schema_drift(records, ["trade_id", "trade_value"])
        assert len(events) == 1
        assert "trade_value" in events[0]["missing_fields"]

    def test_detect_schema_drift_no_drift(self):
        bronze = BronzeIngestionStage("trade_system")
        records = bronze.ingest([{"id": "T001", "trade_id": "T001", "trade_value": "100"}])
        events = bronze.detect_schema_drift(records, ["id", "trade_id", "trade_value"])
        assert len(events) == 0

    def test_record_payload_preserved(self):
        bronze = BronzeIngestionStage("trade_system")
        raw = [{"id": "T001", "trade_id": "T001", "trade_value": "999", "desk": "fx"}]
        records = bronze.ingest(raw)
        assert records[0].payload["desk"] == "fx"


# ------------------------------------------------------------------ #
# Silver transformation
# ------------------------------------------------------------------ #

class TestSilverTransformation:
    def test_valid_records_promoted_to_silver(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        recs = bronze.ingest(sample_raw_trades(3))
        silver = silver_stage.transform(recs, trade_schema())
        assert all(r.layer == MedallionLayer.SILVER for r in silver)

    def test_missing_required_field_quarantines_record(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        recs = bronze.ingest([{"id": "T001", "trade_id": "T001"}])  # missing trade_value
        silver_stage.transform(recs, trade_schema())
        assert silver_stage.quarantine_count == 1

    def test_numeric_coercion_applied(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        recs = bronze.ingest([{
            "id": "T001",
            "trade_id": "T001",
            "instrument": "BOND_A",
            "trade_value": "1500.50",
        }])
        silver = silver_stage.transform(recs, trade_schema())
        assert isinstance(silver[0].payload["trade_value"], float)
        assert silver[0].payload["trade_value"] == 1500.50

    def test_invalid_numeric_quarantines_record(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        recs = bronze.ingest([{
            "id": "T001",
            "trade_id": "T001",
            "instrument": "BOND",
            "trade_value": "not_a_number",
        }])
        silver_stage.transform(recs, trade_schema())
        assert silver_stage.quarantine_count == 1

    def test_transformation_logged_in_lineage(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        recs = bronze.ingest(sample_raw_trades(1))
        silver = silver_stage.transform(recs, trade_schema())
        assert "silver_transform" in silver[0].lineage

    def test_deduplication_removes_duplicates(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        raw = [
            {"id": "T001", "trade_id": "T001", "instrument": "EQ_A", "trade_value": "100"},
            {"id": "T001", "trade_id": "T001", "instrument": "EQ_A", "trade_value": "100"},
        ]
        recs = bronze.ingest(raw)
        silver = silver_stage.transform(recs, trade_schema())
        unique = silver_stage.deduplicate(silver, "trade_id")
        assert len(unique) == 1

    def test_deduplication_keeps_last(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        raw = [
            {"id": "T001", "trade_id": "T001", "instrument": "EQ_A", "trade_value": "100"},
            {"id": "T001", "trade_id": "T001", "instrument": "EQ_A", "trade_value": "200"},
        ]
        recs = bronze.ingest(raw)
        silver = silver_stage.transform(recs, trade_schema())
        unique = silver_stage.deduplicate(silver, "trade_id")
        assert unique[0].payload["trade_value"] == 200.0

    def test_dedup_transformation_logged(self):
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        recs = bronze.ingest(sample_raw_trades(2))
        silver = silver_stage.transform(recs, trade_schema())
        unique = silver_stage.deduplicate(silver, "trade_id")
        assert all("deduplication" in r.transformations_applied for r in unique)


# ------------------------------------------------------------------ #
# Gold aggregation
# ------------------------------------------------------------------ #

class TestGoldAggregation:
    def _make_silver_records(self) -> list[DataRecord]:
        bronze = BronzeIngestionStage("ts")
        silver_stage = SilverTransformationStage()
        raw = [
            {"id": "T001", "trade_id": "T001", "instrument": "EQ_A", "trade_value": "100", "desk": "equities"},
            {"id": "T002", "trade_id": "T002", "instrument": "EQ_B", "trade_value": "200", "desk": "equities"},
            {"id": "T003", "trade_id": "T003", "instrument": "BOND_A", "trade_value": "300", "desk": "fixed_income"},
        ]
        recs = bronze.ingest(raw)
        return silver_stage.transform(recs, trade_schema())

    def test_sum_aggregation(self):
        gold = GoldAggregationStage()
        silver = self._make_silver_records()
        rows = gold.aggregate_by_field(silver, "desk", "trade_value", metric="sum")
        assert len(rows) == 2
        equities_row = next(r for r in rows if r["desk"] == "equities")
        assert equities_row["trade_value_sum"] == 300.0

    def test_count_aggregation(self):
        gold = GoldAggregationStage()
        silver = self._make_silver_records()
        rows = gold.aggregate_by_field(silver, "desk", "trade_value", metric="count")
        equities_row = next(r for r in rows if r["desk"] == "equities")
        assert equities_row["trade_value_count"] == 2

    def test_avg_aggregation(self):
        gold = GoldAggregationStage()
        silver = self._make_silver_records()
        rows = gold.aggregate_by_field(silver, "desk", "trade_value", metric="avg")
        equities_row = next(r for r in rows if r["desk"] == "equities")
        assert equities_row["trade_value_avg"] == 150.0

    def test_portfolio_summary(self):
        gold = GoldAggregationStage()
        silver = self._make_silver_records()
        summary = gold.compute_portfolio_summary(silver)
        assert summary["total_value"] == pytest.approx(600.0)
        assert summary["count"] == 3

    def test_portfolio_summary_empty(self):
        gold = GoldAggregationStage()
        summary = gold.compute_portfolio_summary([])
        assert summary["total_value"] == 0.0
        assert summary["count"] == 0

    def test_gold_row_count_tracked(self):
        gold = GoldAggregationStage()
        silver = self._make_silver_records()
        gold.aggregate_by_field(silver, "desk", "trade_value", metric="sum")
        assert gold.gold_row_count == 2


# ------------------------------------------------------------------ #
# End-to-end pipeline
# ------------------------------------------------------------------ #

class TestMedallionPipeline:
    def test_full_pipeline_run(self):
        pipeline = MedallionPipeline("trade_system")
        result = pipeline.run(
            raw_records=sample_raw_trades(5),
            schema=trade_schema(),
            dedup_key="trade_id",
            gold_group_field="desk",
            gold_metric_field="trade_value",
        )
        assert result["stats"]["bronze_ingested"] == 5
        assert result["stats"]["silver_processed"] == 5
        assert result["stats"]["silver_quarantined"] == 0

    def test_pipeline_quarantines_bad_records(self):
        pipeline = MedallionPipeline("trade_system")
        raw = sample_raw_trades(3)
        raw.append({"id": "TBAD", "trade_id": "TBAD"})  # missing trade_value
        result = pipeline.run(raw, trade_schema())
        assert result["stats"]["silver_quarantined"] == 1

    def test_pipeline_run_stats(self):
        pipeline = MedallionPipeline("trade_system")
        pipeline.run(sample_raw_trades(4), trade_schema())
        stats = pipeline.run_stats
        assert "bronze_ingested" in stats
        assert "silver_processed" in stats
