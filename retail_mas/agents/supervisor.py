"""Supervisor agent: understands the request, makes a short plan and picks the next agent.

It is also the only agent that talks back to the customer mid-conversation: when a question is
pending it pauses the graph with interrupt() and continues with the customer's reply.
LLM: qwen3:4b (see models.py). Some decisions are fixed in code on purpose, e.g. an explicit
"cancel ORD-..." always goes to the order agent, whatever the LLM says.
"""
import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from matrace.tracing.collector import observe_resume

from ..models import supervisor_model
from ..objects import AgentResult, SupervisorOutput
from ..prompts import PROMPT_VERSION
from ..prompts.supervisor import supervisor_system_prompt
from ..state import RetailState
from ..tools.order_actions import requested_action
from .common import customer_id, failure, finish, invoke_structured, recovery_prompt


supervisor_llm = supervisor_model.with_structured_output(SupervisorOutput).with_config(
    run_name="supervisor_decision", metadata={"prompt_version": PROMPT_VERSION}
)

ORDER_ID = re.compile(r"\bORD-\d+\b", re.IGNORECASE)


def latest_order_id(messages):
    # Only human text supplies identifiers; assistant/model text is not evidence.
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            if match := ORDER_ID.search(message.content):
                return match.group().upper()
    return None


def supervisor_node(state: RetailState) -> dict:
    new_messages = []
    if question := state.get("clarification_question"):
        reply = interrupt({"question": question})
        observe_resume(reply)
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("Resume with a non-empty human reply string.")
        new_messages.append(HumanMessage(content=reply.strip()))

    messages = [*state["messages"], *new_messages]
    order_id = (state["order_id"] if new_messages and state.get("pending_action")
                else latest_order_id(messages) or state.get("order_id"))
    pending = state.get("pending_agent")
    previous_result = state.get("agent_result") or {}
    if not pending and previous_result.get("status") == "needs_information":
        pending = previous_result["agent"]  # Also resume checkpoints made before this field existed.
    if new_messages and pending:
        # A name/email/order-ID answer belongs to the saved task, not a new intent.
        decision = {"plan": state.get("plan", []), "intent": state.get("intent"), "next_agent": state["next_agent"],
                    "order_id": order_id, "user_id": state.get("user_id"),
                    "customer_request": state.get("customer_request", ""),
                    "order_topic": state.get("order_topic"), "clarification_question": None}
        return {**decision, "messages": new_messages, "agent_result": None,
                "pending_agent": pending, "supervisor_history": [{**decision, "source": "human_resume", "resume_agent": pending}]}

    context = {"order_id": order_id, "user_id": state.get("user_id"),
               "identified_customer_id": customer_id(state)}
    try:
        response = invoke_structured(supervisor_llm, [
            SystemMessage(content=recovery_prompt(supervisor_system_prompt, state, "supervisor") + "\nKnown state: " + json.dumps(context)),
            *messages,
        ])
    except Exception as exc:
        update = failure("supervisor", exc, [])
        update["messages"] = new_messages + update["messages"]
        return {**update, "order_id": order_id, "pending_action": None}

    decision = response.model_dump()
    decision["customer_request"] = next((message.content for message in reversed(messages)
                                         if isinstance(message, HumanMessage)), "")
    # Preserve explicit identifiers even if the classifier omits/hallucinates them.
    decision["order_id"] = order_id
    decision["user_id"] = response.user_id or state.get("user_id")
    action = requested_action(decision["customer_request"])
    if action:
        decision["next_agent"] = "order"
        decision["order_topic"] = "cancellations" if action == "cancel_order" else "returns"
    if response.intent == "unsupported" and not action:
        update = finish(AgentResult(
            agent="supervisor", status="denied", reason_code="unsupported_request",
            customer_message="I can help with retail identity, order, and policy questions.",
        ))
        update["messages"] = new_messages + update["messages"]
        return {**decision, **update, "pending_action": None, "supervisor_history": [decision]}
    if response.intent in {"order", "delivery"} and response.next_agent != "policy":
        decision["next_agent"] = "order"
    if decision["next_agent"] == "order":
        if decision["order_topic"] is None:
            decision["order_topic"] = {"order": "status", "delivery": "status",
                                       "refund/return": "returns"}.get(response.intent)
        # Required fields are checked in code, not in a model-generated question.
        decision["clarification_question"] = None if order_id else "What is your order ID?"
        pending = "order" if not order_id else None
    else:
        decision["order_topic"] = None
        pending = None
        if decision["next_agent"] == "policy":
            # All public policy topics are answerable without identifiers.
            decision["clarification_question"] = None
    if decision["clarification_question"]:
        new_messages.append(AIMessage(content=decision["clarification_question"]))
    return {**decision, "messages": new_messages, "agent_result": None, "pending_action": None,
            "pending_agent": pending, "supervisor_history": [decision]}
