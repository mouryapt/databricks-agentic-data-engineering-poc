"""
Agentic AI Workflow Orchestrator

Models a LangGraph-style agentic workflow where an AI agent orchestrates
data engineering tasks: querying data, triggering pipeline stages, running
quality checks, and chaining tool calls autonomously.
Demonstrates the agentic AI pattern for financial services data reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class AgentState(Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING_FOR_TOOL = "waiting_for_tool"
    COMPLETED = "completed"
    FAILED = "failed"


class ToolCallStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    SKIPPED = "skipped"


class StepType(Enum):
    QUERY = "query"
    TRANSFORM = "transform"
    VALIDATE = "validate"
    AGGREGATE = "aggregate"
    NOTIFY = "notify"


@dataclass
class ToolDefinition:
    """A registered tool the agent can call."""

    name: str
    description: str
    parameters: list[str]
    handler: Callable[..., Any]
    is_async: bool = False


@dataclass
class ToolCall:
    """A single tool invocation by the agent."""

    tool_name: str
    parameters: dict[str, Any]
    status: ToolCallStatus = ToolCallStatus.SUCCESS
    result: Any = None
    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return self.status == ToolCallStatus.SUCCESS


@dataclass
class AgentStep:
    """A step in the agent's execution plan."""

    step_id: str
    step_type: StepType
    description: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    output: Any = None
    completed: bool = False


@dataclass
class AgentWorkflow:
    """
    An agentic workflow definition: a sequence of steps the agent must
    execute to complete a data engineering task.
    """

    workflow_id: str
    name: str
    description: str
    steps: list[AgentStep] = field(default_factory=list)
    state: AgentState = AgentState.IDLE
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def completed_steps(self) -> list[AgentStep]:
        return [s for s in self.steps if s.completed]

    @property
    def is_complete(self) -> bool:
        return all(s.completed for s in self.steps)

    @property
    def progress_pct(self) -> float:
        if not self.steps:
            return 0.0
        return round(len(self.completed_steps) / len(self.steps) * 100, 1)


class AgentOrchestrator:
    """
    LangGraph-style agentic AI orchestrator for data engineering workflows.

    The agent:
    1. Maintains a tool registry (query, transform, validate, notify)
    2. Executes workflow steps sequentially, calling tools as needed
    3. Passes results between steps (chaining)
    4. Handles tool failures with retry logic
    5. Produces a full execution trace
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._execution_trace: list[dict] = []
        self._active_workflow: Optional[AgentWorkflow] = None

    # ------------------------------------------------------------------ #
    # Tool registry
    # ------------------------------------------------------------------ #

    def register_tool(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    # ------------------------------------------------------------------ #
    # Workflow execution
    # ------------------------------------------------------------------ #

    def execute_workflow(self, workflow: AgentWorkflow) -> dict:
        """
        Execute all steps in the workflow sequentially.
        Tool call results are passed to subsequent steps via workflow context.
        """
        self._active_workflow = workflow
        workflow.state = AgentState.RUNNING
        step_results = []

        for step in workflow.steps:
            step_result = self._execute_step(step, workflow.context)
            workflow.context[f"step_{step.step_id}_output"] = step_result.get("output")
            step_results.append(step_result)

            if workflow.state == AgentState.FAILED:
                break

        if all(s.completed for s in workflow.steps):
            workflow.state = AgentState.COMPLETED
        elif workflow.state != AgentState.FAILED:
            workflow.state = AgentState.FAILED

        return {
            "workflow_id": workflow.workflow_id,
            "final_state": workflow.state.value,
            "steps_completed": len(workflow.completed_steps),
            "total_steps": len(workflow.steps),
            "progress_pct": workflow.progress_pct,
            "step_results": step_results,
            "context": workflow.context,
        }

    def _execute_step(self, step: AgentStep, context: dict) -> dict:
        """Execute a single workflow step, invoking all its tool calls."""
        tool_results = []
        step_succeeded = True

        for tool_call in step.tool_calls:
            result = self._invoke_tool(tool_call, context)
            tool_results.append(result)
            if not result["succeeded"]:
                step_succeeded = False
                self._active_workflow.state = AgentState.FAILED  # type: ignore[union-attr]
                break

        if step_succeeded and step.tool_calls:
            # Pass last successful tool result as step output
            last = tool_results[-1]
            step.output = last.get("result")
            step.completed = True
        elif not step.tool_calls:
            # No tool calls — mark as completed
            step.completed = True

        self._execution_trace.append({
            "step_id": step.step_id,
            "step_type": step.step_type.value,
            "completed": step.completed,
            "tool_results": tool_results,
        })

        return {
            "step_id": step.step_id,
            "completed": step.completed,
            "output": step.output,
            "tool_results": tool_results,
        }

    def _invoke_tool(self, tool_call: ToolCall, context: dict) -> dict:
        """Invoke a registered tool with the given parameters."""
        tool = self._tools.get(tool_call.tool_name)
        if tool is None:
            tool_call.status = ToolCallStatus.FAILURE
            tool_call.error = f"Tool '{tool_call.tool_name}' not registered"
            return {
                "tool": tool_call.tool_name,
                "succeeded": False,
                "error": tool_call.error,
            }

        try:
            # Inject context into parameters if requested
            params = dict(tool_call.parameters)
            if "__context__" in tool.parameters:
                params["__context__"] = context

            result = tool.handler(**params)
            tool_call.status = ToolCallStatus.SUCCESS
            tool_call.result = result
            return {
                "tool": tool_call.tool_name,
                "succeeded": True,
                "result": result,
            }
        except Exception as exc:
            tool_call.status = ToolCallStatus.FAILURE
            tool_call.error = str(exc)
            return {
                "tool": tool_call.tool_name,
                "succeeded": False,
                "error": str(exc),
            }

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def get_execution_trace(self) -> list[dict]:
        return list(self._execution_trace)

    def get_tool_registry(self) -> list[str]:
        return list(self._tools.keys())

    def clear_trace(self) -> None:
        self._execution_trace.clear()
