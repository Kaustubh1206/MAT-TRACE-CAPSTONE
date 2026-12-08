"""Return and cancellation rules, written as plain Python (no LLM decides eligibility).

The order agent calls check_order_eligibility. The rules follow policies P4-P6 and P9 in
data/retail_v3/policies/policies.json, using the dataset's fixed evaluation date.
"""
from datetime import date

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from matrace.tracing.collector import observe_nested_tool

from .lookup import get_policy, owned_order, runtime_database


def order_return_decision(order, item_id, quantity, today, condition=None, packaging=None, seal=None):
    """Walk through the return rules in order and stop at the first one that decides the case."""
    def outcome(kind, reason, message, question=None, **details):
        return {"outcome": kind, "reason_code": reason, "explanation": message,
                "question": question, "eligible": kind == "eligible", **details}

    items = order["items"]
    if not item_id and len(items) > 1:
        choices = "; ".join(f"{i['item_id']} ({i['product_name']})" for i in items)
        question = f"Which item would you like to return? {choices}"
        return outcome("needs_information", "item_required", question, question)
    item = next((i for i in items if i["item_id"] == item_id), None) if item_id else items[0]
    if not item:
        return outcome("ineligible", "item_unavailable", "That item is unavailable in this order.")
    if not item["delivered_on"] or item["fulfillment_status"] != "delivered":
        return outcome("ineligible", "item_not_delivered", "This item has not been delivered, so it cannot be returned yet.")
    if order["payment_status"] != "paid":
        return outcome("ineligible", "payment_not_captured", "The order has no captured payment available for this return.")
    available = item["quantity"] - item["returned_quantity"] - item["pending_return_quantity"]
    if available <= 0:
        return outcome("ineligible", "return_already_requested", f"{item['returned_quantity']} unit(s) are already returned and {item['pending_return_quantity']} are pending return. No units remain for another request; no duplicate return can be requested.")
    if quantity is None and available > 1:
        question = f"How many units of {item['item_id']} would you like to return? {available} are available."
        return outcome("needs_information", "quantity_required", question, question)
    quantity = 1 if quantity is None else quantity
    if quantity < 1 or quantity > available:
        return outcome("ineligible", "invalid_return_quantity", f"Choose between 1 and {available} available units.")
    age = (today - date.fromisoformat(item["delivered_on"])).days
    if age < 0:
        raise ValueError("An item delivery date is in the future")
    # A damage claim may require review; it never converts directly to approval.
    actual_condition = (condition if item["condition"] == "unknown" or condition in {"damaged", "used", "tried_on"}
                        else item["condition"]) or item["condition"]
    if actual_condition == "damaged":
        reported = date.fromisoformat(item["damage_reported_on"]) if item["damage_reported_on"] else today
        report_age = (reported - date.fromisoformat(item["delivered_on"])).days
        if 0 <= report_age <= 7:
            return outcome("needs_review", "damage_review_required",
                           f"Damage was reported {report_age} days after delivery, within the 7-day review window. "
                           "This requires human review, including for perishable or final-sale goods. "
                           "No review case has been submitted and no return or refund has been approved.",
                           days_since_delivery=age, policy_rules=["P6"])
        return outcome("ineligible", "damage_report_window_expired",
                       "The 7-day damage-review exception has expired. Discretionary assistance may be requested, but no exception or refund is promised.")
    if item["final_sale"] or not item["returnable"] or item["category"] == "perishable":
        reason = "final_sale" if item["final_sale"] else "item_not_returnable"
        explanation = ("This item is marked final sale, so it is excluded from change-of-mind returns."
                       if item["final_sale"] else "This item is marked nonreturnable or is perishable, so it is excluded from change-of-mind returns.")
        return outcome("ineligible", reason, explanation)
    window = {"standard": 45 if order["membership_at_purchase"] == "plus" else 30,
              "electronics": 14, "hygiene": 30}[item["category"]]
    category = item["category"]
    rule_explanation = (f"Standard-category items use membership at purchase ({order['membership_at_purchase']}); later membership changes do not extend that window."
                        if category == "standard" else
                        "Electronics have a 14-day window for every membership tier."
                        if category == "electronics" else
                        "Hygiene items must be unused and sealed and have a 30-day window.")
    if age > window:
        return outcome("ineligible", "return_window_expired",
                       f"This item was delivered {age} days ago, outside its {window}-day return window. " + rule_explanation)
    actual_packaging = False if packaging is False else (packaging if item["original_packaging"] is None else item["original_packaging"])
    actual_seal = "opened" if seal == "opened" else (seal if item["seal"] == "unknown" else item["seal"])
    if actual_condition == "unknown" or actual_packaging is None or (item["category"] == "hygiene" and actual_seal == "unknown"):
        question = ("Is the item unused or only tried on, with its original packaging?"
                    if category == "standard" else "Is the item unused and in its original packaging?")
        if category == "hygiene":
            question += " Is it still sealed?"
        return outcome("needs_information", "item_condition_required", question, question)
    if item["category"] == "hygiene" and actual_seal != "sealed":
        return outcome("ineligible", "opened_hygiene_item", "Opened hygiene items cannot be returned for change of mind.")
    acceptable = {"unused", "tried_on"} if item["category"] == "standard" else {"unused"}
    if actual_condition not in acceptable or not actual_packaging:
        return outcome("ineligible", "item_condition_ineligible", "The item's condition or packaging does not meet the return policy.")
    value = item["line_total_cents"] * quantity
    details = {"item_id": item["item_id"], "quantity": quantity, "days_since_delivery": age,
               "window_days": window, "policy_rules": ["P4", "P5"]}
    if value % item["quantity"] == 0:
        details["merchandise_value_cents"] = value // item["quantity"]
    value_note = ""
    if "merchandise_value_cents" in details:
        cents = details["merchandise_value_cents"]
        value_note = f" Paid merchandise value: USD {cents // 100}.{cents % 100:02d} before applicable tax; this is not an approved refund."
    return outcome("eligible", "return_eligible",
                   f"{quantity} unit(s) of {item['item_id']} are eligible: delivered {age} days ago, "
                   f"within the {window}-day window. {rule_explanation} "
                   f"{available} unit(s) remain available after earlier returns or requests. "
                   "Explicit confirmation is required before submission. "
                   "No return has been requested or refund issued." + value_note, **details)


def cancellation_decision(order):
    """Only an order that has not shipped yet ("pending") can be cancelled."""
    allowed = order["status"] == "pending"
    explanation = f"Order {order['order_id']} is {order['status']}. " + (
        "It is eligible for cancellation after explicit confirmation. " if allowed
        else "It cannot be cancelled through this flow. "
    ) + "No cancellation or refund has been performed."
    return {"eligible": allowed, "outcome": "eligible" if allowed else "ineligible",
            "reason_code": "cancellation_eligible" if allowed else "order_not_cancellable",
            "explanation": explanation}


@tool
def check_order_eligibility(customer_id: str, order_id: str, topic: str,
                            item_id: str | None = None, quantity: int | None = None,
                            condition: str | None = None, packaging: bool | None = None,
                            seal: str | None = None, config: RunnableConfig = None) -> dict:
    """Check returns/cancellation rules against the dataset clock and an authorized order."""
    # Check ownership again here instead of trusting an order record passed in by an agent.
    database = runtime_database(config)
    order = owned_order(database, customer_id, order_id)
    if order is None:
        return {"status": "unavailable"}

    # The rule text is read through get_policy, so a policy fault (F3) also affects this check.
    policy = observe_nested_tool(get_policy, {"topic": topic}, {"configurable": {"retail_database": database}})
    if policy["status"] != "found":
        return {"status": "unsupported"}

    today = date.fromisoformat(database["evaluation_date"])  # fixed dataset date, not the real clock
    result = {"status": "checked", "policy_version": policy["version"], "rule": policy["answer"],
              "evaluation_date": today.isoformat()}
    if topic == "returns":
        result.update(order_return_decision(order, item_id, quantity, today, condition, packaging, seal))
    elif topic == "cancellations":
        result.update(cancellation_decision(order))
    return result
