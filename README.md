# Lead Data Engineer POC — Databricks Medallion Pipeline / Agentic AI / TDD Data Quality

Hands-on proof-of-concept demonstrating Azure Databricks data platform engineering patterns: Bronze→Silver→Gold medallion architecture with PySpark-compatible pipeline logic, agentic AI workflow orchestration (LangGraph-style tool-calling agents), and a TDD-driven data quality framework — built for greenfield financial services data platform delivery.

## Modules

### `medallion_pipeline/` — Medallion Architecture Pipeline Engine
Models a full Bronze → Silver → Gold data pipeline:
- **Bronze**: raw ingestion with lineage stamping and schema drift detection
- **Silver**: field-level validation, null checking, numeric type coercion, record quarantine, deduplication by key
- **Gold**: group-level aggregation (sum/count/avg/min/max) and financial portfolio summary computation
- End-to-end `MedallionPipeline` orchestrator with run statistics
- Models the platform used to deliver real-time portfolio insights with sub-second query latency

### `agentic_workflow/` — Agentic AI Workflow Orchestrator
Implements a LangGraph-style agentic workflow engine:
- Tool registry with typed `ToolDefinition` objects (query, transform, validate, notify, aggregate)
- Sequential step execution with tool-call chaining — outputs from each step are passed to subsequent steps via workflow context
- Full `AgentWorkflow` state machine (IDLE → RUNNING → COMPLETED/FAILED)
- Graceful failure handling: unregistered tools, runtime exceptions, partial workflow completion
- Execution trace for observability and debugging
- Models agentic regulatory data reconciliation workflows automating Databricks SQL queries and Delta Lake lookups

### `data_quality/` — TDD-Driven Data Quality Framework
pytest-compatible data quality testing framework for PySpark-style datasets:
- **Schema validation**: required column presence checks (CRITICAL severity)
- **Null checks**: configurable null percentage tolerance per column (CRITICAL)
- **Range checks**: numeric value bounds validation (WARNING severity)
- **Uniqueness checks**: duplicate key detection (CRITICAL)
- **Row count checks**: min/max record count assertions
- **Golden dataset comparison**: actual vs expected output matching (core TDD pattern)
- `get_summary()` with `pipeline_can_proceed` gate based on critical failure count

## Test Coverage

```
72 tests — 100% passing

medallion_pipeline/ — 24 tests (bronze ingestion, silver transforms/dedup, gold aggregation, e2e pipeline)
agentic_workflow/   — 23 tests (tool registry, invocation, multi-step workflow, failure handling, trace)
data_quality/       — 25 tests (schema, null, range, uniqueness, row count, golden comparison, summary)
```

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Architecture

```
databricks-agentic-data-engineering-poc/
├── medallion_pipeline/
│   └── pipeline_engine.py      # Bronze→Silver→Gold pipeline with lineage
├── agentic_workflow/
│   └── agent_orchestrator.py   # LangGraph-style agentic tool-call orchestration
├── data_quality/
│   └── quality_framework.py    # TDD data quality checks (schema/null/range/golden)
└── tests/
    ├── conftest.py
    ├── test_medallion_pipeline.py
    ├── test_agentic_workflow.py
    └── test_data_quality.py
```

## Key Scenarios Demonstrated

- Medallion architecture Bronze→Silver→Gold data promotion with schema drift detection, type coercion, and record quarantine for financial trade data
- Agentic AI workflow orchestrating multi-step data engineering tasks via tool-calling agents with context chaining and failure recovery
- TDD approach with golden dataset comparison, schema validation, and null/uniqueness checks blocking pipeline promotion on critical failures
- Financial services portfolio summary aggregation from cleaned Silver layer records
