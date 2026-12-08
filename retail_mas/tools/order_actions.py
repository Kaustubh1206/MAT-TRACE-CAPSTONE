"""The only tool that changes data: cancel an order, submit a return, or post an approved refund.

An action is first proposed (PendingAction), the customer must answer "yes", and the tool then
checks eligibility again before writing to the run's private database copy.
Every write is stored once in database["transactions"] under its operation ID, so repeating
the same operation does not apply it twice.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from matrace.tracing.collector import observe_nested_tool

from .eligibility import check_order_eligibility
from .lookup import owned_order


Action = Literal["cancel_order", "submit_return", "process_refund"]


class PendingAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation_id: str
    action: Action
    customer_id: str
    order_id: str
    item_id: str | None = None
    quantity: PositiveInt | None = None
    condition: str | None = None
    packaging: bool | None = None
    seal: str | None = None
    refund_id: str | None = None
    amount_cents: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_target(self):
        if self.action in {"submit_return", "process_refund"} and (not self.item_id or not self.quantity):
            raise ValueError("An item and quantity are required")
        if self.action == "process_refund" and (not self.refund_id or not self.amount_cents):
            raise ValueError("An approved refund ID and amount are required")
        return self

    def description(self) -> str:
        if self.action == "cancel_order":
            return f"cancel order {self.order_id}"
        if self.action == "submit_return":
            return f"submit a return for {self.quantity} unit(s) of {self.item_id} on order {self.order_id}"
        dollars, cents = divmod(self.amount_cents, 100)
        return (f"process approved refund {self.refund_id} of USD {dollars}.{cents:02d} "
                f"for order {self.order_id} in the simulation")


def requested_action(request):
    """Recognize explicit action requests separately from eligibility questions."""
    if not isinstance(request, str):
        return None
    text = request.strip().casefold()
    prefix = r"(?:(?:can you|could you|i want to|i'd like to)\s+)?(?:please\s+)?"
    for action, phrase in (("cancel_order", r"cancel\b"),
                           ("submit_return", r"(?:return\b|submit (?:a |the )?return\b)"),
                           ("process_refund", r"process (?:the |my |approved )?refund\b")):
        if re.match(prefix + phrase + r"(?!\s+(?:policy|rules|window|eligibility)\b)", text):
            return action
    return None


def confirmation_choice(reply, action):
    """Accept explicit confirmation only for the action described in the pause."""
    answer = " ".join(reply.casefold().strip().rstrip(".!").split())
    if answer in {"yes", "confirm", "yes, confirm"}:
        return "confirmed"
    if re.match(r"^(?:no\b|decline\b|do not\b|don't\b|never mind\b)", answer):
        return "declined"
    if action.action == "cancel_order":
        order_id = re.escape(action.order_id.casefold())
        if re.fullmatch(rf"yes,? cancel (?:order )?{order_id}", answer):
            return "confirmed"
    return "clarify"


def approved_refund(order, refund_id):
    """Resolve a specific, previously approved refund on a captured payment."""
    if order is None:
        return None, "order_unavailable"
    refunds = order.get("refunds", [])
    refund = next((entry for entry in refunds if entry["refund_id"] == refund_id), None)
    if refund is None:
        return None, "refund_unavailable"
    if refund["status"] == "posted":
        return None, "refund_already_posted"
    if refund["status"] != "approved" or order.get("payment_status") != "paid":
        return None, "refund_not_approved"
    item = next((item for item in order["items"] if item["item_id"] == refund["item_id"]), None)
    active = [entry for entry in refunds if entry["status"] in {"approved", "posted"}]
    refunded_quantity = sum(entry["quantity"] or 0 for entry in active if entry["item_id"] == refund["item_id"])
    reserved_cents = sum(entry["amount_cents"] for entry in active)
    if (not item or not refund["quantity"] or refunded_quantity > item["returned_quantity"]
            or not 0 < refund["amount_cents"] <= reserved_cents <= order["total_cents"]
            or refund["payment_method"] != "original_payment_method"):
        return None, "invalid_refund_record"
    return refund, None


def apply_confirmed_action(database, action, eligibility):
    """Write an already-confirmed, revalidated action to a private runtime copy."""
    order = owned_order(database, action.customer_id, action.order_id)
    if order is None:
        return {"status": "denied", "reason_code": "order_unavailable"}

    if action.action == "process_refund":
        refund, reason = approved_refund(order, action.refund_id)
        if reason:
            return {"status": "denied", "reason_code": reason}
        if (refund["amount_cents"], refund["item_id"], refund["quantity"]) != (
            action.amount_cents, action.item_id, action.quantity
        ):
            return {"status": "denied", "reason_code": "refund_changed"}
        refund["status"] = "posted"
        refund["posted_on"] = database["evaluation_date"]
        reason = "refund_processed"
        change = {"field": "refund.status", "refund_id": action.refund_id, "before": "approved", "after": "posted"}
    elif not eligibility.get("eligible"):
        return {"status": "denied", "reason_code": eligibility.get("reason_code", "action_ineligible"),
                "explanation": eligibility.get("explanation")}
    elif action.action == "cancel_order":
        order["status"] = "cancelled"
        reason = "order_cancelled"
        change = {"field": "order.status", "before": "pending", "after": "cancelled"}
    else:
        if (eligibility.get("item_id"), eligibility.get("quantity")) != (action.item_id, action.quantity):
            return {"status": "denied", "reason_code": "return_target_changed"}
        item = next(item for item in order["items"] if item["item_id"] == action.item_id)
        before = item["pending_return_quantity"]
        item["pending_return_quantity"] += action.quantity
        reason = "return_submitted"
        change = {"field": "item.pending_return_quantity", "item_id": action.item_id,
                  "before": before, "after": item["pending_return_quantity"]}

    result = {"status": "completed", "reason_code": reason, "order_id": action.order_id,
              "action": action.action, "operation_id": action.operation_id, "change": change}
    database["transactions"][action.operation_id] = {"request": action.model_dump(), "result": result}
    return result


@tool
def execute_order_action(proposal: dict, reply: str, config: RunnableConfig) -> dict:
    """Apply one explicitly confirmed action to the order node's private working copy."""
    action = PendingAction.model_validate(proposal)
    if confirmation_choice(reply, action) != "confirmed":
        return {"status": "denied", "reason_code": "confirmation_required"}
    database = config["configurable"]["retail_database"]
    prior = database["transactions"].get(action.operation_id)
    if prior:
        if prior["request"] != action.model_dump():
            return {"status": "denied", "reason_code": "operation_conflict"}
        return {**prior["result"], "replayed": True}
    eligibility = {}
    if action.action != "process_refund":
        topic = "cancellations" if action.action == "cancel_order" else "returns"
        arguments = action.model_dump(include={"customer_id", "order_id", "item_id", "quantity",
                                               "condition", "packaging", "seal"})
        eligibility = observe_nested_tool(check_order_eligibility, {**arguments, "topic": topic}, config)
    return apply_confirmed_action(database, action, eligibility)
