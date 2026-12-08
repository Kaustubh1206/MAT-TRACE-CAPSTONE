"""Helpers shared by all agents.

- invoke_structured / call_tool: call an LLM or a tool and record it for the MA-TRACE trace (Phase 3).
- finish / failure: turn an AgentResult into the state update every agent returns.
- recovery_prompt / call_lookup: only used in recovery replays (Phase 7); they add recovery
  feedback to a prompt or allow one retry of a failed read. In a normal run they change nothing.
"""
import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from matrace.tracing.collector import observe_operation, observe_tool

from ..models import specialist_model
from ..objects import AgentResult, IdentityOutput, OrderOutput, PolicyOutput, SupervisorOutput
from ..recovery import LOOKUP_RETRY_PROMPT, READ_CHECKS, REPLAY_INSTRUCTIONS, LookupRetryDecision


lookup_retry_llm = specialist_model.with_structured_output(LookupRetryDecision).with_config(run_name="lookup_retry_decision")


def recovery_prompt(prompt, state, agent, *, at_lookup_failure=False):
    # Track the field as consumed only when it contributes to an agent's prompt.
    if dict.get(state, "lookup_retry_enabled") and not at_lookup_failure:
        return prompt
    feedback = dict.get(state, "recovery_feedback")
    if feedback is None or feedback.get("agent") not in (None, agent):
        return prompt
    instruction = REPLAY_INSTRUCTIONS.get((feedback.get("strategy"), feedback.get("agent")))
    if instruction is None:
        return prompt
    return (
        prompt + "\nRecovery feedback for this replay. Follow the original request, policy, authorization, and confirmation rules. "
        + REPLAY_INSTRUCTIONS[(state["recovery_feedback"]["strategy"], feedback["agent"])]
    )


def invoke_structured(model, messages):
    with observe_operation("model_call") as observation:
        response = model.invoke(messages)
        if isinstance(response, (SupervisorOutput, IdentityOutput, OrderOutput, PolicyOutput, LookupRetryDecision)):
            observation["structured_output"] = response
        else:
            observation["output_type"] = type(response).__name__
        return response


def call_tool(tool, arguments, events, database=None, *, writes_database=False):
    """Native tool spans plus a compact state record linked to the agent result."""
    event = {"id": str(uuid4()), "tool": tool.name, "arguments": arguments,
             "started_at": datetime.now(timezone.utc).isoformat()}
    started = perf_counter()
    events.append(event)
    try:
        config = {"metadata": {"evidence_id": event["id"]}}
        if database is not None:
            config["configurable"] = {"retail_database": database}
        def without_writes():
            scratch = {**config, "configurable": {"retail_database": deepcopy(database)}}
            return tool.invoke(arguments, config=scratch)

        event["result"] = observe_tool(
            tool.name, arguments, lambda: tool.invoke(arguments, config=config), event_id=event["id"],
            without_writes=without_writes if writes_database else None,
        )
        return event["result"]
    except Exception as exc:
        event["error"] = type(exc).__name__
        event["error_message"] = str(exc)
        raise
    finally:
        event["duration_ms"] = round((perf_counter() - started) * 1000, 3)


def call_lookup(tool, arguments, events, database, *, state, agent):
    """Offer each experimental replay one model-selected repeat of a read-only call."""
    try:
        return call_tool(tool, arguments, events, database)
    except (TimeoutError, RuntimeError) as error:
        if (not state.get("lookup_retry_enabled") or tool.name not in READ_CHECKS
                or not any(arguments.values())
                or any(event.get("lookup_retry_requested") for event in state.get("tool_history", []))):
            raise
        try:
            decision = invoke_structured(lookup_retry_llm, [
                SystemMessage(content=recovery_prompt(LOOKUP_RETRY_PROMPT, state, agent, at_lookup_failure=True)),
                HumanMessage(content=json.dumps({"tool": tool.name, "arguments": arguments,
                                                  "error_type": type(error).__name__})),
            ])
        except Exception:
            decision = None
        if isinstance(decision, LookupRetryDecision) and decision.retry_lookup:
            events[-1]["lookup_retry_requested"] = True
            return call_tool(tool, arguments, events, database)
        raise


def finish(result: AgentResult, events=None, **updates):
    """The standard state update an agent returns at the end of its step."""
    events = events or []
    data = result.model_dump()
    return {
        "agent_result": data,
        "agent_history": [data],
        "tool_history": events,
        "messages": [AIMessage(content=result.customer_message)],
        "clarification_question": result.question,
        "pending_agent": result.agent if result.status == "needs_information" else None,
        **updates,
    }


def failure(agent, exc, events):
    """Turn an exception (LLM error or tool error) into a failed AgentResult."""
    reason = "model_error"
    if events and "error" in events[-1]:
        reason = "tool_error"
    elif isinstance(exc, (ValidationError, OutputParserException)):
        reason = "invalid_model_output"
    return finish(AgentResult(
        agent=agent, status="failed", reason_code=reason,
        customer_message="I could not complete this step. Please try again later.",
        evidence=[event["id"] for event in events], error=type(exc).__name__,
    ), events)


def customer_id(state):
    """The identified customer: trusted session ID first, otherwise the identity agent's result."""
    return state.get("verified_user_id") or state.get("identity_state", {}).get("customer_id")


EMAIL = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
