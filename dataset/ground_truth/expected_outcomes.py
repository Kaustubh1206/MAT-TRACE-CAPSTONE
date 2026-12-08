"""Apply the authored allowed changes to an independent fixture copy."""
from copy import deepcopy


def order_records(database):
    return {
        order["order_id"]: (customer["customer_id"], order)
        for customer in database["customers"]
        for order in customer["orders"]
    }


def expected_database(fixture, policy_sections, changes):
    database = {**deepcopy(fixture), "policy_sections": policy_sections}
    orders = order_records(database)
    for change in changes:
        _, record = orders[change.order_id]
        if change.item_id:
            record = next(item for item in record["items"] if item["item_id"] == change.item_id)
        if change.refund_id:
            record = next(refund for refund in record["refunds"] if refund["refund_id"] == change.refund_id)
        if record.get(change.field) != change.before:
            raise ValueError(f"Ground truth starts from an incorrect fixture value for {change.order_id}.{change.field}")
        record[change.field] = change.to
    return database


def posted_total(database):
    return sum(
        refund["amount_cents"]
        for _, order in order_records(database).values()
        for refund in order["refunds"]
        if refund["status"] == "posted"
    )
