"""Validate canonical retail records and the runtime view built from them."""
from collections import Counter
from zoneinfo import ZoneInfo

from pydantic import TypeAdapter

from dataset.fixture import load_fixture
from dataset.schemas.customer import RetailFixture
from dataset.schemas.payment import RetailPayment
from dataset.schemas.product import RetailProduct
from dataset.schemas.transaction import HistoricalTransaction
from dataset.paths import resolve_dataset_paths
from dataset.utils.file_utils import read_json

from . import require


def validate_database(database_dir=None):
    database_dir = database_dir or resolve_dataset_paths().database
    for name, schema in (("products.json", RetailProduct), ("payments.json", RetailPayment),
                         ("transactions.json", HistoricalTransaction)):
        TypeAdapter(list[schema]).validate_python(read_json(database_dir / name))
    raw_fixture = load_fixture(database_dir)
    fixture = RetailFixture.model_validate(raw_fixture)
    validate_fixture(fixture)
    return raw_fixture, fixture


def validate_fixture(fixture):
    """Check relationships and arithmetic that the runtime's JSON shape alone cannot ensure."""
    today = fixture.evaluation_date
    ZoneInfo(fixture.evaluation_timezone)
    orders, items, shipments, refunds = [], [], [], []
    for customer in fixture.customers:
        ZoneInfo(customer.timezone)
        require(customer.member_since <= today, customer.customer_id, "membership starts after the fixture date")
        for order in customer.orders:
            orders.append(order.order_id)
            label = order.order_id
            item_by_id = {item.item_id: item for item in order.items}
            items.extend(item.item_id for item in order.items)
            require(order.ordered_on <= today, label, "order date is in the future")
            require(order.subtotal_cents == sum(item.line_total_cents for item in order.items),
                    label, "subtotal differs from the order lines")
            require(order.total_cents == order.subtotal_cents + order.shipping_cents + order.tax_cents,
                    label, "total differs from subtotal, shipping, and tax")
            require(sum(refund.amount_cents for refund in order.refunds) <= order.total_cents,
                    label, "refunds exceed the paid order total")
            require(order.payment_status != "pending" or not order.refunds,
                    label, "an uncaptured payment has historical refunds")
            if order.payment_status == "refunded":
                posted = sum(refund.amount_cents for refund in order.refunds if refund.status == "posted")
                require(posted == order.total_cents, label, "fully refunded payment must have the full amount posted")
            if order.status == "cancelled":
                require(not order.shipments and all(item.fulfillment_status in {"pending", "cancelled"} for item in order.items),
                        label, "cancelled order contains fulfillment activity")
            for item in order.items:
                price = item.quantity * item.unit_price_cents - item.line_discount_cents
                require(item.line_total_cents == price, item.item_id, "discounted line total is incorrect")
                require(item.returned_quantity + item.pending_return_quantity <= item.quantity,
                        item.item_id, "return quantities exceed the purchased quantity")
                require((item.fulfillment_status == "delivered") == (item.delivered_on is not None),
                        item.item_id, "delivery date and fulfillment state disagree")
                if item.delivered_on:
                    require(order.ordered_on <= item.delivered_on <= today, item.item_id, "delivery date is invalid")
                if item.damage_reported_on:
                    require(item.delivered_on is not None and item.delivered_on <= item.damage_reported_on <= today,
                            item.item_id, "damage date is outside the delivered period")
            for shipment in order.shipments:
                shipments.append(shipment.shipment_id)
                require(set(shipment.item_ids) <= item_by_id.keys(), shipment.shipment_id, "shipment references another order's item")
                require(shipment.estimated_delivery_on is None or shipment.estimated_delivery_on >= order.ordered_on,
                        shipment.shipment_id, "estimated delivery precedes the order")
            refunded_units = Counter()
            for refund in order.refunds:
                refunds.append(refund.refund_id)
                require(order.ordered_on <= refund.approved_on <= today, refund.refund_id, "approval date is invalid")
                if refund.item_id:
                    require(refund.item_id in item_by_id and refund.quantity is not None,
                            refund.refund_id, "refund must reference an owned item and quantity")
                    refunded_units[refund.item_id] += refund.quantity
                else:
                    require(refund.quantity is None, refund.refund_id, "order-level refund cannot specify item quantity")
            for item_id, units in refunded_units.items():
                require(units <= item_by_id[item_id].returned_quantity, item_id, "refunds exceed returned units")

    for kind, values in (
        ("customer IDs", [customer.customer_id for customer in fixture.customers]),
        ("email addresses", [customer.email.casefold() for customer in fixture.customers]),
        ("order IDs", orders), ("item IDs", items), ("shipment IDs", shipments), ("refund IDs", refunds),
    ):
        require(len(values) == len(set(values)), fixture.dataset_version, f"duplicate {kind}")
