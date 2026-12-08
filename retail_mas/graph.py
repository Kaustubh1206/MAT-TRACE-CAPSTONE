"""Phase 1: the retail multi-agent system as a LangGraph graph.

    START -> supervisor -> (identity) -> order or policy -> END

The supervisor reads the request and picks a specialist. If the customer is not identified yet,
the identity agent runs first. Whenever information is missing, control goes back to the
supervisor, which pauses the graph and asks the customer (LangGraph "interrupt").
"""
import os
from contextlib import nullcontext
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from matrace.tracing.collector import TraceRecorder

from .agents.common import customer_id, finish
from .agents.identity import identity_node
from .agents.order import order_node
from .agents.policy import policy_node
from .agents.supervisor import supervisor_node
from .objects import AgentResult
from .state import RetailInput, RetailOutput, RetailState
from .tools.lookup import load_database, owned_order

# LangSmith cannot trace anything when LANGSMITH_AGENT_ENVIRONMENT is set without LANGSMITH_AGENT_ID
# (it prints "EnvAddressError" / "No indexed run ID" for every step). Normal project tracing only
# needs LANGSMITH_TRACING, LANGSMITH_API_KEY and LANGSMITH_PROJECT, so drop the incomplete setting.
if os.environ.get("LANGSMITH_AGENT_ENVIRONMENT") and not os.environ.get("LANGSMITH_AGENT_ID"):
    del os.environ["LANGSMITH_AGENT_ENVIRONMENT"]

# State fields copied into execution_history before and after every step.
RECORDED_FIELDS = ("intent", "order_topic", "order_id", "next_agent", "pending_agent",
                   "clarification_question", "agent_result", "pending_action", "identity_state", "policy_state")


def route_supervisor(state: RetailState) -> str:
    """Decide which node runs after the supervisor."""
    result = state.get("agent_result")
    if result and result["agent"] == "supervisor":
        return END  # Unsupported request or a model failure.
    if state.get("clarification_question"):
        return "supervisor"  # Checkpoint first, then pause for the human.
    pending = state.get("pending_agent")
    if pending == "order" and not customer_id(state):
        return "identity"
    if pending:
        return pending
    if state["next_agent"] == "order" and not customer_id(state):
        return "identity"
    return state["next_agent"]


def route_specialist(state: RetailState) -> str:
    """Decide which node runs after identity / order / policy."""
    result = state["agent_result"]
    if result["status"] == "needs_information":
        return "supervisor"  # The supervisor owns all human interruptions.
    if (result["agent"] == "identity" and result["status"] == "completed"
            and state["next_agent"] == "order"):
        return "order"  # Continue the original order request after identification.
    return END


def observed_order_change(state, update):
    """If this step changed an order (cancel / return / refund), return the order before and after."""
    if "runtime_database" not in update or "runtime_database" not in state:
        return None
    references = update["agent_result"]["references"]
    customer_id, order_id = references["customer_id"], references["order_id"]
    before = owned_order(state["runtime_database"], customer_id, order_id)
    after = owned_order(update["runtime_database"], customer_id, order_id)
    return {"order_id": order_id, "operation_id": references["operation_id"],
            "before": before, "after": after}


def execution_record(name, state, after, destination, started_at, start, invocation, update):
    """A compact summary of this step that is kept in the graph state (execution_history)."""
    execution_id = after["execution_id"]
    sequence = len(state.get("execution_history", [])) + 1
    before_values = {key: state.get(key) for key in RECORDED_FIELDS}
    after_values = {key: after.get(key) for key in RECORDED_FIELDS}
    return {
        "execution_id": execution_id,
        "invocation_id": invocation.id if invocation else f"{execution_id}:{sequence}",
        "sequence": sequence, "node": name, "route": destination,
        "started_at": started_at, "duration_ms": round((perf_counter() - start) * 1000, 3),
        "before": before_values, "after": after_values,
        "state_changes": [key for key in RECORDED_FIELDS if before_values[key] != after_values[key]],
        "tool_events": update.get("tool_history", []),
    }


def observed_node(name, node, route, dataset_paths=None):
    """Wrap an agent so that every step is recorded.

    The wrapper (1) sets up the run on the first step, (2) calls the agent, (3) works out where the
    graph goes next, and (4) records the step twice: in the MA-TRACE trace file (Phase 3, only when a
    TraceRecorder is passed as the graph context) and in the state's execution_history.
    """
    def invoke(state: RetailState, runtime: Runtime):
        start = perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        trace = runtime.context if isinstance(runtime.context, TraceRecorder) else None
        attempt = runtime.execution_info.node_attempt if runtime.execution_info else 1

        with trace.node(name, state, attempt - 1) if trace else nullcontext() as invocation:
            # 1. First step of the run: execution ID and a fresh database copy.
            setup = {}
            if "execution_id" not in state:
                setup["execution_id"] = trace.execution_id if trace else str(uuid4())
            try:
                if "runtime_database" not in state:
                    setup["runtime_database"] = load_database(dataset_paths)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                update = finish(AgentResult(
                    agent=name, status="failed", reason_code="fixture_error",
                    customer_message="The synthetic retail data could not be loaded.",
                    error=type(exc).__name__,
                ))
            else:
                # 2. Run the agent. With tracing on, invocation.inputs records which state fields it reads.
                if invocation:
                    invocation.inputs.update(setup)
                update = node(invocation.inputs if invocation else {**state, **setup})

            # 3. Where does the graph go next?
            changes = {**setup, **update}
            after = {**state, **changes}
            destination = route(after)

            # 4. Record the step.
            if invocation:
                result = update.get("agent_result") or {}
                failed = result.get("status") == "failed"
                error = {"type": result.get("error"), "reason_code": result["reason_code"]} if failed else None
                invocation.record(changes, "failed" if failed else "completed", destination,
                                  error=error, database_changes=observed_order_change(state, update))
            execution = execution_record(name, state, after, destination, started_at, start, invocation, update)
            return {**changes, "execution_history": [execution]}

    return invoke


def build_graph(checkpointer=None, *, dataset_paths=None):
    """Create the graph. Pass a checkpointer (e.g. InMemorySaver) so the graph can pause for the customer."""
    builder = StateGraph(RetailState, input_schema=RetailInput, output_schema=RetailOutput)
    builder.add_node("supervisor", observed_node("supervisor", supervisor_node, route_supervisor, dataset_paths))
    for name, node in (("identity", identity_node), ("order", order_node), ("policy", policy_node)):
        builder.add_node(name, observed_node(name, node, route_specialist, dataset_paths))
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route_supervisor,
                                 {name: name for name in ("supervisor", "identity", "order", "policy", END)})
    for name in ("identity", "order", "policy"):
        builder.add_conditional_edges(name, route_specialist,
                                     {target: target for target in ("supervisor", "order", END)})
    return builder.compile(checkpointer=checkpointer)


# Used by `langgraph dev`, which supplies its own checkpointer.
graph = build_graph()
