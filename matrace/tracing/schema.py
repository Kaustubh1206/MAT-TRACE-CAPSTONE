"""Phase 3: the exact shape of every trace event (pydantic checks each line when a trace is read).

Every event carries trace_id, execution_id, task_id and event_id. Events that belong to an agent
step also carry invocation_id (the step), agent and step number. See collector.py for when each
event is written.
"""

from typing import Annotated, Literal

from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, NonNegativeInt, PositiveInt, StringConstraints,
    model_validator,
)


Identifier = Annotated[str, StringConstraints(min_length=1)]
Latency = Annotated[float, Field(ge=0, allow_inf_nan=False)]
JsonObject = dict[str, JsonValue]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoutingDecision(Record):
    source: Identifier
    destination: Identifier | None


class Interrupt(Record):
    id: Identifier
    value: JsonValue


class Event(Record):
    schema_version: Literal[1]
    trace_id: Identifier
    task_id: Identifier
    execution_id: Identifier
    event_id: Identifier


class ExecutionStarted(Event):
    event_type: Literal["execution_started"]
    started_at: AwareDatetime


class ExecutionFinished(Event):
    event_type: Literal["execution_finished"]
    ended_at: AwareDatetime
    duration_ms: Latency
    termination: Literal["completed", "awaiting_input", "failed", "aborted"]
    final_result: JsonObject | None
    error: JsonObject | None
    last_invocation_id: Identifier | None


class EntryRoute(Event, RoutingDecision):
    event_type: Literal["route"]
    step: Literal[0]


class InvocationEvent(Event):
    invocation_id: Identifier
    parent_invocation_id: Identifier | None
    agent: Identifier
    step: PositiveInt


class TimedInvocationEvent(InvocationEvent):
    started_at: AwareDatetime
    ended_at: AwareDatetime
    duration_ms: Latency
    error: JsonObject | None

    @model_validator(mode="after")
    def validate_timing(self):
        if self.ended_at < self.started_at:
            raise ValueError("Invocation end time precedes its start")
        return self


class RecordedOrderChange(Record):
    """The order record before and after a write (cancel / return / refund)."""
    order_id: Identifier
    operation_id: Identifier
    before: JsonObject
    after: JsonObject


class NodeInvocation(TimedInvocationEvent):
    """One agent step. This is the main event: Transition Units are built from it."""
    event_type: Literal["node_invocation"]
    status: Literal["completed", "interrupted", "failed"]
    retry_count: NonNegativeInt
    agent_input: JsonObject
    agent_output: JsonObject
    state_before: JsonObject
    state_after: JsonObject
    state_changes: list[JsonObject]
    state_fields_consumed: list[Identifier]
    state_fields_produced: list[Identifier]
    state_producers: dict[str, Identifier | None]
    route: RoutingDecision
    interrupts: list[Interrupt]
    database_changes: RecordedOrderChange | None


class ModelCall(TimedInvocationEvent):
    event_type: Literal["model_call"]
    structured_output: JsonObject | None = None
    output_type: str | None = None


class ToolCall(TimedInvocationEvent):
    """One tool call and what the agent got back (a response or an error)."""
    event_type: Literal["tool_call"]
    tool_name: Identifier
    tool_arguments: JsonObject
    tool_response: JsonValue = None

    @model_validator(mode="after")
    def validate_response(self):
        if "tool_response" not in self.model_fields_set and self.error is None:
            raise ValueError("Tool call requires an observed response or error")
        return self


class HumanResume(InvocationEvent):
    event_type: Literal["human_resume"]
    reply: JsonValue
    received_at: AwareDatetime


TraceEvent = Annotated[
    ExecutionStarted | ExecutionFinished | EntryRoute | NodeInvocation | ModelCall | ToolCall | HumanResume,
    Field(discriminator="event_type"),
]
