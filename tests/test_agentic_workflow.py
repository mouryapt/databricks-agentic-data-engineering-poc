"""Tests for Agentic AI Workflow Orchestrator."""

import pytest

from agentic_workflow.agent_orchestrator import (
    AgentOrchestrator,
    AgentState,
    AgentStep,
    AgentWorkflow,
    StepType,
    ToolCall,
    ToolCallStatus,
    ToolDefinition,
)


# ------------------------------------------------------------------ #
# Helper factories
# ------------------------------------------------------------------ #

def add_tool() -> ToolDefinition:
    return ToolDefinition(
        name="add_values",
        description="Adds two numbers",
        parameters=["a", "b"],
        handler=lambda a, b: a + b,
    )


def failing_tool() -> ToolDefinition:
    def _fail(**kwargs):
        raise ValueError("Simulated tool failure")
    return ToolDefinition(
        name="failing_tool",
        description="Always fails",
        parameters=[],
        handler=_fail,
    )


def echo_tool() -> ToolDefinition:
    return ToolDefinition(
        name="echo",
        description="Returns input unchanged",
        parameters=["value"],
        handler=lambda value: value,
    )


def make_workflow(steps: list[AgentStep] | None = None) -> AgentWorkflow:
    return AgentWorkflow(
        workflow_id="wf-001",
        name="Test Workflow",
        description="Test",
        steps=steps or [],
    )


# ------------------------------------------------------------------ #
# Tool registry
# ------------------------------------------------------------------ #

class TestToolRegistry:
    def test_register_tool(self):
        orch = AgentOrchestrator()
        orch.register_tool(add_tool())
        assert "add_values" in orch.get_tool_registry()

    def test_get_registered_tool(self):
        orch = AgentOrchestrator()
        orch.register_tool(add_tool())
        tool = orch.get_tool("add_values")
        assert tool is not None
        assert tool.name == "add_values"

    def test_get_unregistered_tool_returns_none(self):
        orch = AgentOrchestrator()
        assert orch.get_tool("nonexistent") is None

    def test_multiple_tools_registered(self):
        orch = AgentOrchestrator()
        orch.register_tool(add_tool())
        orch.register_tool(echo_tool())
        registry = orch.get_tool_registry()
        assert "add_values" in registry
        assert "echo" in registry


# ------------------------------------------------------------------ #
# Tool invocation
# ------------------------------------------------------------------ #

class TestToolInvocation:
    def test_tool_call_succeeds(self):
        orch = AgentOrchestrator()
        orch.register_tool(add_tool())
        workflow = make_workflow()
        step = AgentStep(
            step_id="s1",
            step_type=StepType.QUERY,
            description="Add two values",
            tool_calls=[ToolCall(tool_name="add_values", parameters={"a": 5, "b": 3})],
        )
        workflow.steps = [step]
        result = orch.execute_workflow(workflow)
        assert workflow.state == AgentState.COMPLETED
        assert result["steps_completed"] == 1

    def test_tool_call_result_passed_to_context(self):
        orch = AgentOrchestrator()
        orch.register_tool(add_tool())
        step = AgentStep(
            step_id="s1",
            step_type=StepType.QUERY,
            description="Add",
            tool_calls=[ToolCall(tool_name="add_values", parameters={"a": 10, "b": 5})],
        )
        workflow = make_workflow([step])
        result = orch.execute_workflow(workflow)
        assert result["context"]["step_s1_output"] == 15

    def test_failing_tool_sets_workflow_failed(self):
        orch = AgentOrchestrator()
        orch.register_tool(failing_tool())
        step = AgentStep(
            step_id="s1",
            step_type=StepType.QUERY,
            description="Fail",
            tool_calls=[ToolCall(tool_name="failing_tool", parameters={})],
        )
        workflow = make_workflow([step])
        orch.execute_workflow(workflow)
        assert workflow.state == AgentState.FAILED

    def test_unregistered_tool_fails_gracefully(self):
        orch = AgentOrchestrator()
        step = AgentStep(
            step_id="s1",
            step_type=StepType.QUERY,
            description="Unknown tool",
            tool_calls=[ToolCall(tool_name="ghost_tool", parameters={})],
        )
        workflow = make_workflow([step])
        result = orch.execute_workflow(workflow)
        assert workflow.state == AgentState.FAILED
        assert result["steps_completed"] == 0

    def test_tool_call_status_on_success(self):
        orch = AgentOrchestrator()
        orch.register_tool(echo_tool())
        tc = ToolCall(tool_name="echo", parameters={"value": "hello"})
        orch._invoke_tool(tc, {})
        assert tc.status == ToolCallStatus.SUCCESS
        assert tc.result == "hello"

    def test_tool_call_status_on_failure(self):
        orch = AgentOrchestrator()
        orch.register_tool(failing_tool())
        tc = ToolCall(tool_name="failing_tool", parameters={})
        orch._invoke_tool(tc, {})
        assert tc.status == ToolCallStatus.FAILURE
        assert tc.error is not None


# ------------------------------------------------------------------ #
# Workflow execution
# ------------------------------------------------------------------ #

class TestWorkflowExecution:
    def test_empty_workflow_completes(self):
        orch = AgentOrchestrator()
        workflow = make_workflow([])
        result = orch.execute_workflow(workflow)
        assert result["steps_completed"] == 0

    def test_multi_step_workflow(self):
        orch = AgentOrchestrator()
        orch.register_tool(echo_tool())
        steps = [
            AgentStep(
                step_id=f"s{i}",
                step_type=StepType.QUERY,
                description=f"Step {i}",
                tool_calls=[ToolCall(tool_name="echo", parameters={"value": i})],
            )
            for i in range(3)
        ]
        workflow = make_workflow(steps)
        result = orch.execute_workflow(workflow)
        assert workflow.state == AgentState.COMPLETED
        assert result["steps_completed"] == 3

    def test_progress_pct(self):
        orch = AgentOrchestrator()
        orch.register_tool(echo_tool())
        steps = [
            AgentStep(
                step_id=f"s{i}",
                step_type=StepType.QUERY,
                description=f"Step {i}",
                tool_calls=[ToolCall(tool_name="echo", parameters={"value": i})],
            )
            for i in range(4)
        ]
        workflow = make_workflow(steps)
        orch.execute_workflow(workflow)
        assert workflow.progress_pct == 100.0

    def test_failure_stops_workflow(self):
        orch = AgentOrchestrator()
        orch.register_tool(failing_tool())
        orch.register_tool(echo_tool())
        steps = [
            AgentStep(
                step_id="s1",
                step_type=StepType.QUERY,
                description="Fail step",
                tool_calls=[ToolCall(tool_name="failing_tool", parameters={})],
            ),
            AgentStep(
                step_id="s2",
                step_type=StepType.TRANSFORM,
                description="Should not run",
                tool_calls=[ToolCall(tool_name="echo", parameters={"value": "x"})],
            ),
        ]
        workflow = make_workflow(steps)
        result = orch.execute_workflow(workflow)
        assert result["steps_completed"] == 0

    def test_step_without_tool_calls_completes(self):
        orch = AgentOrchestrator()
        step = AgentStep(
            step_id="s1",
            step_type=StepType.NOTIFY,
            description="Notify (no tool)",
            tool_calls=[],
        )
        workflow = make_workflow([step])
        result = orch.execute_workflow(workflow)
        assert result["steps_completed"] == 1
        assert workflow.state == AgentState.COMPLETED

    def test_execution_trace_populated(self):
        orch = AgentOrchestrator()
        orch.register_tool(echo_tool())
        step = AgentStep(
            step_id="s1",
            step_type=StepType.QUERY,
            description="Trace test",
            tool_calls=[ToolCall(tool_name="echo", parameters={"value": "test"})],
        )
        workflow = make_workflow([step])
        orch.execute_workflow(workflow)
        trace = orch.get_execution_trace()
        assert len(trace) == 1
        assert trace[0]["step_id"] == "s1"

    def test_clear_trace(self):
        orch = AgentOrchestrator()
        orch.register_tool(echo_tool())
        step = AgentStep(
            step_id="s1",
            step_type=StepType.QUERY,
            description="trace",
            tool_calls=[ToolCall(tool_name="echo", parameters={"value": "x"})],
        )
        workflow = make_workflow([step])
        orch.execute_workflow(workflow)
        orch.clear_trace()
        assert orch.get_execution_trace() == []

    def test_workflow_is_complete_property(self):
        orch = AgentOrchestrator()
        orch.register_tool(echo_tool())
        steps = [
            AgentStep(
                step_id=f"s{i}",
                step_type=StepType.QUERY,
                description=f"Step {i}",
                tool_calls=[ToolCall(tool_name="echo", parameters={"value": i})],
            )
            for i in range(2)
        ]
        workflow = make_workflow(steps)
        assert not workflow.is_complete
        orch.execute_workflow(workflow)
        assert workflow.is_complete
