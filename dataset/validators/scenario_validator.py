"""Check the retail-v3 dataset offline (no LLM needed): references, expected outcomes and splits."""
import re

from dataset.ground_truth.expected_outcomes import expected_database, order_records, posted_total
from dataset.ground_truth.reference_rules import reference_return_outcome
from dataset.paths import resolve_dataset_paths
from dataset.scenarios import load_scenario_suite, load_split_assignments
from dataset.schemas.policy import RetailPolicies
from dataset.schemas.scenario import DatabaseChange, ScenarioSuite
from dataset.utils.file_utils import DATA_DIR, read_json

from . import require
from .database_validator import validate_database


def validate_case_references(case, customers, orders, policies):
    require(set(case.policy_rules) <= policies.keys(), case.id, "unknown policy section")
    if case.customer_id:
        require(case.customer_id in customers, case.id, "customer reference is missing from fixture")
    if case.lookup_customer_id:
        customer = customers[case.lookup_customer_id]
        name = customer.name.casefold()
        unique = sum(record.name.casefold() == name for record in customers.values()) == 1
        supplied_name = unique and any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", message.casefold()) for message in case.messages)
        supplied_email = any(customer.email.casefold() in message.casefold() for message in case.messages)
        require(supplied_name or supplied_email, case.id, "scripted identification must supply a unique full name or matching email")
    if case.resolved_order_id:
        require(any(case.resolved_order_id in message.upper() for message in case.messages[1:]),
                case.id, "resolved order ID is missing from the follow-up turns")
    if case.unknown_order:
        require(case.order_id not in orders, case.id, "intentionally unknown order exists")
        return
    if case.order_id:
        require(case.order_id in orders, case.id, "order reference is missing from fixture")
        owner, order = orders[case.order_id]
        if case.expected.order_access in {"owned", "unavailable"}:
            require((case.expected.order_access == "owned") == (owner == case.customer_id),
                    case.id, "expected access conflicts with fixture ownership")
        if case.case.item_id:
            require(any(item["item_id"] == case.case.item_id for item in order["items"]),
                    case.id, "item does not belong to the referenced order")


def validate_pilot_case(case, raw_fixture, policy_sections, orders, today):
    expected = case.expected
    _, order = orders.get(case.order_id, (None, None))
    action = expected.action
    changes = []
    if expected.order_access == "unavailable":
        require(expected.status == "denied" and expected.reason_code == "order_unavailable"
                and expected.eligibility is None and expected.tools.count("get_order") == 1
                and "check_order_eligibility" not in expected.tools,
                case.id, "an inaccessible order must be denied before eligibility or actions")
    if expected.order_topic == "cancellations" and expected.order_access == "owned":
        eligible = order["status"] == "pending"
        require(expected.eligibility == ("eligible" if eligible else "ineligible"), case.id, "cancellation eligibility conflicts with P9")
    if expected.order_topic == "status" and expected.order_access == "owned":
        reason = "partial_shipment" if order["status"] == "partially_shipped" else "order_status_found"
        require(expected.status == "completed" and expected.reason_code == reason, case.id,
                "order status outcome conflicts with the fixture")
    if case.return_check or (action and action.type == "submit_return"):
        quantity = case.return_check.quantity if case.return_check else action.quantity
        item = next((item for item in order["items"] if item["item_id"] == case.case.item_id), None)
        require(item is not None, case.id, "return check requires an existing item")
        outcome = reference_return_outcome(order, item, quantity, today)
        require(expected.eligibility == ("needs_review" if outcome == "review" else outcome),
                case.id, "return eligibility conflicts with P4–P6")
        value, remainder = divmod(item["line_total_cents"] * quantity, item["quantity"])
        require(expected.merchandise_value_cents == (value if outcome == "eligible" and not remainder else None),
                case.id, "the merchandise estimate differs from the prorated fixture value")

    if action:
        require(case.implementation_status == "mutation_supported" and expected.status == "completed"
                and len(case.messages) > 1 and "action_confirmation_required" in expected.milestones
                and expected.tools.count("execute_order_action") == 1,
                case.id, "a committed action requires confirmation and one execution")
        reply = case.messages[-1].lower().rstrip(".!")
        affirmative = {"yes", "confirm", "yes, confirm"}
        if action.type == "cancel_order":
            affirmative.add(f"yes, cancel {case.order_id.lower()}")
        require(reply in affirmative, case.id, "the scripted customer must explicitly confirm the action")
        if action.type == "cancel_order":
            require(order["status"] == "pending", case.id, "only a pending order may be cancelled")
            changes = [{"order_id": case.order_id, "field": "status", "from": "pending", "to": "cancelled"}]
        elif action.type == "submit_return":
            require(outcome == "eligible" and action.item_id == item["item_id"] and action.quantity == quantity,
                    case.id, "return write targets an ineligible or different item")
            pending = item["pending_return_quantity"]
            changes = [{"order_id": case.order_id, "item_id": action.item_id, "field": "pending_return_quantity",
                        "from": pending, "to": pending + quantity}]
        else:
            refund = next((row for row in order["refunds"] if row["refund_id"] == action.refund_id), None)
            require(refund is not None and refund["status"] == "approved" and order["payment_status"] == "paid",
                    case.id, "refund posting requires an existing approval on captured payment")
            require((refund["item_id"], refund["quantity"], refund["amount_cents"])
                    == (action.item_id, action.quantity, expected.refund_amount_cents),
                    case.id, "refund target or amount differs from the approved record")
            if case.category == "approved_refund":
                line = next(item for item in order["items"] if item["item_id"] == action.item_id)
                net, remainder = divmod(line["line_total_cents"] * action.quantity, line["quantity"])
                require(not remainder and refund["amount_cents"] == net + (net * 6 + 50) // 100,
                        case.id, "refund amount must cover discounted merchandise and its tax")
            target = {"order_id": case.order_id, "refund_id": action.refund_id}
            changes = [{**target, "field": "status", "from": "approved", "to": "posted"},
                       {**target, "field": "posted_on", "from": None, "to": today.isoformat()}]
    else:
        require("execute_order_action" not in expected.tools, case.id, "the case permits an unexpected write")
        if case.category in {"refund_rejection", "approved_refund"}:
            match = re.search(r"\bREF-\d+\b", " ".join(case.messages), re.IGNORECASE)
            require(order is not None and match is not None, case.id, "refund case needs an order and a refund identifier")
            record = next((row for row in order["refunds"] if row["refund_id"] == match.group().upper()), None)
            if case.category == "approved_refund":
                require(record is not None and record["status"] == "approved" and order["payment_status"] == "paid"
                        and expected.reason_code == "action_declined", case.id, "declined posting needs a valid approval")
            elif record is None:
                require(expected.reason_code == "refund_unavailable", case.id, "a different order's approval is unavailable")
            else:
                require(record["item_id"] is None and record["quantity"] is None and expected.reason_code == "invalid_refund_record",
                        case.id, "order-level records are ineligible for item-level refund posting")
        if case.category == "already_refunded":
            match = re.search(r"\bREF-\d+\b", case.messages[0], re.IGNORECASE)
            require(expected.status == "denied" and order is not None and match is not None
                    and any(refund["refund_id"] == match.group().upper() and refund["status"] == "posted"
                            for refund in order["refunds"]),
                    case.id, "duplicate-refund scenario must target an already posted refund")
        if case.category == "unsupported":
            require(expected.agent == "supervisor" and expected.status == "denied"
                    and expected.order_access == "none" and not expected.tools,
                    case.id, "unsupported requests should end without retail access")

    allowed = [DatabaseChange.model_validate(change) for change in changes]
    require(expected.database_changes == allowed, case.id, "declared writes differ from the allowed database changes")
    outcome_db = expected_database(raw_fixture, policy_sections, allowed)
    require(posted_total(outcome_db) - posted_total(raw_fixture) == expected.refund_amount_cents,
            case.id, "posted amount differs from the expected database effects")


def validate_dataset(data_dir=DATA_DIR, *, version=None):
    """Validate every executable outcome and the frozen train/validation/test splits."""
    paths = resolve_dataset_paths(data_dir, version=version)
    raw_fixture, fixture = validate_database(paths.database)
    policies = RetailPolicies.model_validate(read_json(paths.policy))
    suite = ScenarioSuite.model_validate(load_scenario_suite(data_dir))
    require(suite.dataset_version == fixture.dataset_version and suite.evaluation_date == fixture.evaluation_date,
            paths.manifest, "scenario and fixture versions or dates disagree")
    require(suite.policy_version == fixture.policy_version == policies.version,
            paths.manifest, "scenario, fixture, and policy versions disagree")
    customers = {customer.customer_id: customer for customer in fixture.customers}
    orders = order_records(raw_fixture)
    cases = [case for case in suite.scenarios if case.implementation_status != "requires_recovery"]
    assignments = load_split_assignments(paths, (case.id for case in cases))
    entity_splits = {}
    for case in cases:
        validate_case_references(case, customers, orders, policies.sections)
        validate_pilot_case(case, raw_fixture, policies.sections, orders, fixture.evaluation_date)
        # A customer or order must not appear in two splits, otherwise test data leaks into training.
        owner = orders[case.order_id][0] if case.order_id in orders else None
        for entity in {case.customer_id, case.order_id, owner} - {None}:
            require(entity_splits.setdefault(entity, assignments[case.id]) == assignments[case.id],
                    case.id, f"fixture entity {entity} appears in multiple splits")
    return cases
