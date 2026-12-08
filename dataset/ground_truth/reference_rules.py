"""Ground-truth rules for fixture records, independent of the running agents."""
from datetime import date


def reference_return_outcome(order, item, quantity, today):
    """Evaluate the authored return policy on fixture facts, independently of the MAS."""
    available = item["quantity"] - item["returned_quantity"] - item["pending_return_quantity"]
    if available < quantity or item["delivered_on"] is None or order["payment_status"] != "paid":
        return "ineligible"
    delivered = date.fromisoformat(item["delivered_on"])
    age = (today - delivered).days
    if item["condition"] == "damaged":
        if not item["damage_reported_on"]:
            return "needs_information"
        report_age = (date.fromisoformat(item["damage_reported_on"]) - delivered).days
        return "review" if 0 <= report_age <= 7 else "ineligible"
    category = item["category"]
    if item["final_sale"] or not item["returnable"] or category == "perishable":
        return "ineligible"
    window = {"standard": 45 if order["membership_at_purchase"] == "plus" else 30,
              "electronics": 14, "hygiene": 30}[category]
    if not 0 <= age <= window:
        return "ineligible"
    if item["condition"] == "unknown" or item["original_packaging"] is None:
        return "needs_information"
    acceptable = {"unused", "tried_on"} if category == "standard" else {"unused"}
    if item["condition"] not in acceptable or not item["original_packaging"]:
        return "ineligible"
    if category == "hygiene" and item["seal"] != "sealed":
        return "needs_information" if item["seal"] == "unknown" else "ineligible"
    return "eligible"
