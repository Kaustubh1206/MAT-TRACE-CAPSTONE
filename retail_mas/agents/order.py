"""Order agent: order status, return/cancellation eligibility, and confirmed actions.

Flow of one visit to this agent:
1. If an action is waiting for a yes/no, handle the answer (resolve_confirmation).
2. Otherwise decide the topic (status / returns / cancellations), read the order with get_order,
   and then either describe the status, check eligibility, or propose an action that needs
   the customer's confirmation. Only the execute_order_action tool ever changes data.
"""
import json
import re
from copy import deepcopy
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

from ..models import specialist_model
from ..objects import AgentResult, OrderOutput
from ..prompts import PROMPT_VERSION
from ..prompts.order import order_system_prompt
from ..state import RetailState
from ..tools.eligibility import check_order_eligibility
from ..tools.lookup import get_order, owned_order
from ..tools.order_actions import PendingAction, approved_refund, confirmation_choice, execute_order_action, requested_action
from .common import EMAIL, call_lookup, call_tool, customer_id, failure, finish, invoke_structured, recovery_prompt


order_llm = specialist_model.with_structured_output(OrderOutput).with_config(
    run_name="order_classification", metadata={"prompt_version": PROMPT_VERSION}
)

REFUND_ID = re.compile(r"\bREF-\d+\b", re.IGNORECASE)


def active_human_texts(state, original_request):
    messages = [m.content for m in state["messages"] if isinstance(m, HumanMessage) and isinstance(m.content, str)]
    start = next((i for i in range(len(messages) - 1, -1, -1) if messages[i] == original_request), 0)
    return messages[start:]


def return_inputs(order, texts):
    """Read item ID, quantity and condition from the customer's messages with regular expressions.

    If an order has several items and none is named, nothing is guessed: the eligibility
    check will then ask the customer which item they mean.
    """
    inputs = {}
    for text in texts:
        if match := re.search(r"\bITEM-\d+(?:-[A-Z])?\b", text, re.I):
            inputs["item_id"] = match.group().upper()
        else:
            named = [i for i in order["items"] if i["product_name"].casefold() in text.casefold()]
            if len(named) == 1:
                inputs["item_id"] = named[0]["item_id"]
        if match := re.search(r"\b(?:return|quantity|qty)\s*:?\s*(\d+)\b|\b(\d+)\s+units?\b", text, re.I):
            inputs["quantity"] = int(match.group(1) or match.group(2))
        # An email's local part is not an item-condition declaration.
        text = EMAIL.sub("", text).casefold()
        if re.search(r"\bdamaged\b", text) and not re.search(r"\bnot damaged\b", text):
            inputs["condition"] = "damaged"
        elif re.search(r"\bnot unused\b", text):
            inputs["condition"] = "used"
        elif re.search(r"\bunused\b|\bnot used\b", text):
            inputs["condition"] = "unused"
        elif re.search(r"\btried on\b", text):
            inputs["condition"] = "tried_on"
        elif re.search(r"\bused\b", text):
            inputs["condition"] = "used"
        if re.search(r"\b(?:no|without|not in|not with) (?:the )?original packaging\b", text):
            inputs["packaging"] = False
        elif "original packaging" in text:
            inputs["packaging"] = True
        if re.search(r"\b(?:unsealed|opened)\b", text):
            inputs["seal"] = "opened"
        elif re.search(r"\b(?:sealed|unopened)\b", text):
            inputs["seal"] = "sealed"
    return inputs


def order_status_message(order_id, order):
    """Describe the order from recorded facts only. Delivery estimates are labelled as estimates."""
    message = f"Order {order_id} is {order['status']}."
    if order['status'] == 'cancelled':
        return message
    for item in order["items"]:
        message += f" {item['item_id']} ({item['product_name']}) is {item['fulfillment_status']}."
        if item["delivered_on"]:
            message += f" Delivered on {item['delivered_on']}."
    for shipment in order["shipments"]:
        message += f" Shipment {shipment['shipment_id']}: {shipment['tracking_status']}."
        if shipment.get("estimated_delivery_on"):
            message += f" Recorded delivery estimate: {shipment['estimated_delivery_on']} (not a guarantee)."
    return message


def request_confirmation(action, events, references, order_state, explanation=""):
    question = f"{explanation} Confirm that you want me to {action.description()}. Reply yes or no.".strip()
    return finish(AgentResult(
        agent="order", status="needs_information", reason_code="action_confirmation_required",
        customer_message=question, question=question,
        references=references, evidence=[event["id"] for event in events],
    ), events, order_state=order_state, pending_action=action.model_dump())


def resolve_confirmation(state, references, events):
    action = PendingAction.model_validate(state["pending_action"])
    order_state = state.get("order_state", {})
    if (action.customer_id, action.order_id) != (references["customer_id"], references["order_id"]):
        return finish(AgentResult(
            agent="order", status="denied", reason_code="action_context_changed",
            customer_message="The confirmed action no longer matches this customer and order.",
        ), pending_action=None)
    reply = state["messages"][-1].content
    choice = confirmation_choice(reply, action)
    if choice == "clarify":
        return request_confirmation(action, events, references, order_state)
    if choice == "declined":
        return finish(AgentResult(
            agent="order", status="completed", reason_code="action_declined",
            customer_message="I left the order unchanged.", references=references,
        ), pending_action=None)

    # Publish the copy only after a successful tool result. Earlier checkpoints and
    # evidence retain their original values.
    database = deepcopy(state["runtime_database"])
    result = call_tool(execute_order_action, {"proposal": action.model_dump(), "reply": reply},
                       events, database, writes_database=True)
    if result["status"] != "completed":
        return finish(AgentResult(
            agent="order", status="denied", reason_code=result["reason_code"],
            customer_message=result.get("explanation") or "The action no longer meets the requirements. No change was made.",
            references=references, evidence=[events[-1]["id"]],
        ), events, pending_action=None)

    messages = {
        "cancel_order": f"Order {action.order_id} was cancelled in this simulation. No refund was issued.",
        "submit_return": f"A return for {action.quantity} unit(s) of {action.item_id} was submitted and is pending. No refund was issued.",
        "process_refund": f"Approved refund {action.refund_id} was posted to the original payment method in this simulation.",
    }
    record = owned_order(database, action.customer_id, action.order_id)
    return finish(AgentResult(
        agent="order", status="completed", reason_code=result["reason_code"],
        customer_message=messages[action.action], references={**references, "operation_id": action.operation_id},
        evidence=[events[-1]["id"]],
    ), events, pending_action=None, runtime_database=database,
        order_state={**order_state, "record": deepcopy(record), "execution": result})


def propose_refund(order, texts, events, references, order_state):
    refund_id = next((match.group().upper() for text in reversed(texts) if (match := REFUND_ID.search(text))), None)
    if not refund_id:
        question = "What is the approved refund ID?"
        return finish(AgentResult(
            agent="order", status="needs_information", reason_code="refund_id_required",
            customer_message=question, question=question, references=references,
            evidence=[event["id"] for event in events],
        ), events, order_state=order_state)
    refund, reason = approved_refund(order, refund_id)
    if reason:
        return finish(AgentResult(
            agent="order", status="denied", reason_code=reason,
            customer_message=("That refund is already posted." if reason == "refund_already_posted"
                              else "No approved refund for that ID is available to process."),
            references=references, evidence=[event["id"] for event in events],
        ), events, order_state=order_state)
    action = PendingAction(operation_id=str(uuid4()), action="process_refund", **references, refund_id=refund_id,
                           item_id=refund["item_id"], quantity=refund["quantity"], amount_cents=refund["amount_cents"])
    return request_confirmation(action, events, references, order_state)


def check_eligibility_or_propose_action(state, order, topic, action_requested, original_request,
                                        events, references, order_state):
    """Returns/cancellations: run the rule check, then either answer or ask to confirm an action."""
    database = state.get("runtime_database")
    selectors = return_inputs(order, active_human_texts(state, original_request)) if topic == "returns" else {}
    eligibility = call_tool(check_order_eligibility, {**references, "topic": topic, **selectors}, events, database)
    if eligibility["status"] != "checked":
        raise ValueError("Eligibility lookup did not complete")
    references["policy_version"] = eligibility["policy_version"]
    order_state = {**order_state, "record": order, "eligibility": eligibility}

    # The customer explicitly asked to cancel / return and the rules allow it:
    # pause and ask "Confirm that you want me to ...?" before anything is changed.
    wants_action = (action_requested == "cancel_order"
                    or (action_requested == "submit_return" and "item_id" in eligibility))
    if eligibility["eligible"] and wants_action:
        action = PendingAction(
            operation_id=str(uuid4()), action=action_requested, customer_id=references["customer_id"],
            order_id=references["order_id"], item_id=eligibility.get("item_id"), quantity=eligibility.get("quantity"),
            condition=selectors.get("condition"), packaging=selectors.get("packaging"), seal=selectors.get("seal"),
        )
        return request_confirmation(action, events, references, order_state,
                                    eligibility.get("explanation") or eligibility["rule"])

    # Otherwise this was an eligibility question (or the action is not allowed): just answer it.
    status = {"eligible": "completed", "ineligible": "denied",
              "needs_information": "needs_information", "needs_review": "needs_review"}[eligibility["outcome"]]
    if "item_id" in selectors:
        references["item_id"] = selectors["item_id"]
    return finish(AgentResult(
        agent="order", status=status, reason_code=eligibility["reason_code"],
        customer_message=eligibility["explanation"], question=eligibility.get("question"),
        references=references, evidence=[event["id"] for event in events],
    ), events, order_state=order_state)


def order_node(state: RetailState) -> dict:
    """Order agent: one step of an order request (status, return, cancel or refund)."""
    events = []  # tool calls made in this step (they become evidence in the trace)
    owner = customer_id(state)
    order_id = state.get("order_id")
    if not owner or not order_id:
        question = ("Please provide your full name or email address." if not owner
                    else "What is your order ID?")
        return finish(AgentResult(
            agent="order", status="needs_information", reason_code="missing_order_context",
            customer_message=question, question=question,
        ))
    references = {"customer_id": owner, "order_id": order_id}

    try:
        # Second visit after "Confirm that you want me to ...?": handle the yes/no answer.
        if state.get("pending_action"):
            return resolve_confirmation(state, references, events)

        original_request = state.get("customer_request") or next(
            (message.content for message in state["messages"] if isinstance(message, HumanMessage)), ""
        )
        action_requested = requested_action(original_request)  # "cancel_order", "submit_return", ... or None

        # 1. Decide the topic. The supervisor's topic wins; the small LLM's answer is only recorded.
        assigned_topic = state.get("order_topic")
        topic_source = "supervisor"
        if assigned_topic is None:
            assigned_topic = {"order": "status", "delivery": "status", "refund/return": "returns"}.get(state.get("intent"))
            topic_source = "supervisor_intent"
        context = {"original_request": original_request, "assigned_topic": assigned_topic, "order_id": order_id}
        request = invoke_structured(order_llm, [
            SystemMessage(content=recovery_prompt(order_system_prompt, state, "order") + "\nAssigned task: " + json.dumps(context)),
            HumanMessage(content=original_request),
        ])
        topic = assigned_topic or request.topic
        order_state = {"topic": topic, "model_topic": request.topic,
                       "topic_source": topic_source if assigned_topic else "order_model", "record": {}}
        if topic == "unsupported":
            return finish(AgentResult(
                agent="order", status="denied", reason_code="unsupported_order_request",
                customer_message="I can check order status and return or cancellation eligibility, but cannot access refund-payment status or perform actions.",
            ), order_state=order_state)

        # 2. Read the order (only if it belongs to this customer).
        lookup = call_lookup(get_order, references, events, state.get("runtime_database"), state=state, agent="order")
        if lookup["status"] != "found":
            return finish(AgentResult(
                agent="order", status="denied", reason_code="order_unavailable",
                customer_message="This order is unavailable for the identified customer.",
                references=references, evidence=[events[-1]["id"]],
            ), events, order_state=order_state)
        order = lookup["order"]

        # 3. Handle the request.
        if action_requested == "process_refund":
            return propose_refund(order, active_human_texts(state, original_request), events, references,
                                  {**order_state, "record": order})
        if topic != "status":
            return check_eligibility_or_propose_action(state, order, topic, action_requested, original_request,
                                                       events, references, order_state)
        reason = "partial_shipment" if order["status"] == "partially_shipped" else "order_status_found"
        return finish(AgentResult(
            agent="order", status="completed", reason_code=reason,
            customer_message=order_status_message(order_id, order),
            references=references, evidence=[event["id"] for event in events],
        ), events, order_state={**order_state, "record": order})
    except Exception as exc:
        return {**failure("order", exc, events), "pending_action": None}
