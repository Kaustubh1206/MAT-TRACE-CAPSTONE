"""Phase 3: record everything the agents do, as one JSON line per event (a "trace").

One TraceRecorder records one conversation, even when the graph pauses for the customer and
resumes later. It writes these events (their exact fields are in schema.py):

    execution_started   the run begins
    route (step 0)      START -> the first agent
    model_call          an agent's LLM call and its structured answer
    tool_call           a tool call: name, arguments, response or error
    human_resume        the customer's reply after a pause
    node_invocation     one agent step: what it read, what it wrote, its state before/after, where it routed
    execution_finished  the final result (completed / awaiting_input / failed / aborted)

How the agents are connected to the recorder:
  * retail_mas/graph.py wraps every agent step in `recorder.node(...)`;
  * retail_mas/agents/common.py wraps every LLM call in `observe_operation("model_call")`
    and every tool call in `observe_tool(...)`;
  * the supervisor calls `observe_resume(reply)` when the customer answers.
These helpers do nothing when no recorder is active, so the MAS also runs without tracing.

The recorder only sees what an outside observer could see (inputs, outputs, state). It never
writes the fault label or the expected outcome into the trace.
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from langchain_core.messages import BaseMessage
from langgraph.errors import GraphInterrupt
from pydantic import BaseModel


SCHEMA_VERSION = 1
# Append-only logs in the state; they are not recorded again in every step (they would only repeat).
HISTORY_FIELDS = {"agent_history", "supervisor_history", "tool_history", "execution_history"}

# The agent step and the tool/model call that are running right now. A ContextVar works like a
# global variable that is private to the current run, so tools can find "their" step.
_current_node = ContextVar("matrace_invocation", default=None)
_current_operation = ContextVar("matrace_operation", default=None)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def observable(value):
    """Turn messages, pydantic objects and nested values into plain JSON."""
    if isinstance(value, BaseMessage):
        content = value.content
        if isinstance(content, list):  # keep only the text parts of a multi-part message
            content = [part if isinstance(part, str) else part["text"] for part in content
                       if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text" and "text" in part)]
        return {"role": value.type, "content": content}
    if isinstance(value, BaseModel):
        return observable(value.model_dump())
    if isinstance(value, dict):
        return {str(key): observable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [observable(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"type": type(value).__name__}


def state_view(state):
    """The state as it is written to the trace: no history logs, and only a summary of the database."""
    values = {key: observable(value) for key, value in state.items()
              if key not in HISTORY_FIELDS and key != "runtime_database"}
    if "runtime_database" in state:
        database = state["runtime_database"]
        values["runtime_database"] = {
            "fixture": database.get("dataset_version", database.get("policy_version")),
            "transaction_count": len(database.get("transactions", {})),
        }
    return values


class ObservedState(dict):
    """A copy of the state that remembers which fields the agent looked at (its "reads")."""

    def __init__(self, values):
        super().__init__(values)
        self.reads = set()

    def __getitem__(self, key):
        self.reads.add(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self.reads.add(key)
        return super().__contains__(key)

    def get(self, key, default=None):
        self.reads.add(key)
        return super().get(key, default)


class TraceRecorder:
    """Writes the trace of one conversation to a new .jsonl file."""

    def __init__(self, path, *, task_id=None, tool_interceptor=None):
        self.path = path
        self._tool_interceptor = tool_interceptor  # the Phase 2 FaultInjector, or None
        self.execution_id = str(uuid4())
        self.trace_id = str(uuid4())
        self.task_id = task_id or f"manual-{self.execution_id}"
        self.step = 0
        self.previous_invocation = None   # the step that ran last (its "control parent")
        self.interrupted_invocation = None  # the step that paused for the customer
        self.producers = {}  # state field -> the step that last wrote it (gives the data edges)
        self.finished = False

    @property
    def metadata(self):
        return {"trace_id": self.trace_id, "execution_id": self.execution_id, "task_id": self.task_id}

    def __enter__(self):
        self.stream = self.path.open("x", encoding="utf-8")  # "x": never overwrite a trace
        self.started = perf_counter()
        self.emit("execution_started", started_at=utc_now())
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if not self.finished:
                self.finish(None, "failed" if exc_type else "aborted",
                            error={"type": exc_type.__name__} if exc_type else None)
        finally:
            self.stream.close()

    def emit(self, event_type, *, event_id=None, **fields):
        """Write one event as one JSON line."""
        record = {"schema_version": SCHEMA_VERSION, **self.metadata, "event_type": event_type,
                  "event_id": event_id or str(uuid4()), **fields}
        self.stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()

    def finish(self, result, termination, *, error=None):
        self.emit("execution_finished", ended_at=utc_now(), termination=termination,
                  duration_ms=round((perf_counter() - self.started) * 1000, 3),
                  final_result=observable(result), error=error, last_invocation_id=self.previous_invocation)
        self.finished = True

    @contextmanager
    def node(self, agent, state, retry_count):
        """Record one agent step. graph.py calls invocation.record(...) when the step succeeds;
        a pause (interrupt) or an error is recorded here."""
        self.step += 1
        if self.step == 1:
            self.emit("route", step=0, source="__start__", destination=agent)
        invocation = Invocation(self, agent, state, retry_count)
        token = _current_node.set(invocation)
        try:
            yield invocation
        except GraphInterrupt as exc:  # the agent asked the customer a question
            invocation.record(None, "interrupted", None,
                              interrupts=[{"id": pause.id, "value": observable(pause.value)}
                                          for pause in exc.args[0]])
            self.interrupted_invocation = invocation.id
            raise
        except Exception as exc:
            invocation.record(None, "failed", None, error={"type": type(exc).__name__})
            raise
        finally:
            self.previous_invocation = invocation.id
            _current_node.reset(token)


class Invocation:
    """One agent step while it runs: remembers the state before it and the fields it reads."""

    def __init__(self, recorder, agent, state, retry_count):
        self.recorder = recorder
        self.id = str(uuid4())
        self.agent = agent
        self.retry_count = retry_count
        self.step = recorder.step
        self.started_at = utc_now()
        self.start = perf_counter()
        self.before = state_view(state)
        self.inputs = ObservedState(state)  # the agent receives this, so its reads are tracked

    def record(self, update, status, destination, *, error=None, interrupts=None, database_changes=None):
        """Write the node_invocation event for this step."""
        writes = update or {}
        output = state_view(writes)

        # The state after the step = the state before + the agent's update (messages are appended).
        after = {**self.before, **output}
        if "messages" in output:
            after["messages"] = [*self.before.get("messages", []), *output["messages"]]
        changes = [{"field": key, "before": self.before.get(key), "after": value,
                    "producer_invocation_id": self.id}
                   for key, value in after.items() if key not in self.before or self.before[key] != value]
        reads = sorted(self.inputs.reads)

        self.recorder.emit(
            "node_invocation", event_id=self.id, agent=self.agent, invocation_id=self.id, step=self.step,
            parent_invocation_id=self.recorder.previous_invocation, retry_count=self.retry_count,
            status=status, started_at=self.started_at, ended_at=utc_now(),
            duration_ms=round((perf_counter() - self.start) * 1000, 3),
            agent_input={key: self.before[key] for key in reads if key in self.before},
            agent_output=output, state_before=self.before, state_after=after, state_changes=changes,
            state_fields_consumed=reads, state_fields_produced=sorted(writes),
            # For every field this step read: which earlier step wrote it (None = it came from the input).
            state_producers={key: self.recorder.producers.get(key) for key in reads},
            route={"source": self.agent, "destination": destination},
            interrupts=interrupts or [], error=error, database_changes=database_changes,
        )
        self.recorder.producers.update({change["field"]: self.id for change in changes})


@contextmanager
def observe_operation(event_type, *, event_id=None, **inputs):
    """Record a model_call or tool_call inside the current agent step (with timing and errors).

    The caller fills the yielded dict with the outputs, e.g. details["tool_response"] = result.
    """
    invocation = _current_node.get()
    details = {}
    if invocation is None:  # not tracing
        yield details
        return
    operation_id = event_id or str(uuid4())
    parent_id = _current_operation.get() or invocation.id  # nested tool calls point to the outer call
    token = _current_operation.set(operation_id)
    started_at, start = utc_now(), perf_counter()
    error = None
    try:
        yield details
    except Exception as exc:
        error = {"type": type(exc).__name__}
        if event_type == "tool_call":
            error["message"] = str(exc)
        raise
    finally:
        _current_operation.reset(token)
        invocation.recorder.emit(
            event_type, event_id=operation_id, **observable(inputs), **observable(details),
            agent=invocation.agent, invocation_id=invocation.id, parent_invocation_id=parent_id,
            step=invocation.step, started_at=started_at, ended_at=utc_now(),
            duration_ms=round((perf_counter() - start) * 1000, 3), error=error,
        )


def observe_resume(reply):
    """Record the customer's reply; it links the paused step to the step that continues."""
    invocation = _current_node.get()
    if invocation is not None:
        recorder = invocation.recorder
        recorder.emit("human_resume", agent=invocation.agent, invocation_id=invocation.id,
                      parent_invocation_id=recorder.interrupted_invocation, step=invocation.step,
                      reply=observable(reply), received_at=utc_now())
        recorder.interrupted_invocation = None


def observe_tool(name, arguments, invoke, *, event_id=None, without_writes=None):
    """Run a tool and record what its caller received. A fault injector, if attached, runs it instead."""
    with observe_operation("tool_call", event_id=event_id, tool_name=name, tool_arguments=arguments) as observation:
        node = _current_node.get()
        intercept = node.recorder._tool_interceptor if node else None
        if intercept:
            result = intercept(node.agent, name, node.id, _current_operation.get(), invoke, without_writes)
        else:
            result = invoke()
        observation["tool_response"] = result
        return result


def observe_nested_tool(tool, arguments, config):
    """Record a tool that is called from inside another tool (e.g. get_policy inside the eligibility check)."""
    return observe_tool(tool.name, arguments, lambda: tool.func(**arguments, config=config))
