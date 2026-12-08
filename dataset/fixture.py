"""Build the graph's nested runtime view from the canonical retail records."""

from .paths import resolve_dataset_paths
from .utils.file_utils import read_json, records_by_id


def load_fixture(database_dir=None):
    if database_dir is None:
        database_dir = resolve_dataset_paths().database
    fixture = read_json(database_dir / "customers.json")
    customers = records_by_id(fixture["customers"], "customer_id")
    products = records_by_id(read_json(database_dir / "products.json"), "product_id")
    orders = records_by_id(read_json(database_dir / "orders.json"), "order_id")
    payments = records_by_id(read_json(database_dir / "payments.json"), "payment_id")
    transactions = records_by_id(read_json(database_dir / "transactions.json"), "refund_id")

    for customer in customers.values():
        customer["orders"] = []
    for payment in payments.values():
        order = orders[payment["order_id"]]
        if order["payment_id"] != payment["payment_id"]:
            raise ValueError(f"Payment {payment['payment_id']} does not match its order")
        payment["refunds"] = []
    for refund in transactions.values():
        payments[refund.pop("payment_id")]["refunds"].append(refund)
    for order in orders.values():
        customer = customers[order.pop("customer_id")]
        payment = payments[order.pop("payment_id")]
        if payment["order_id"] != order["order_id"]:
            raise ValueError(f"Order {order['order_id']} does not match its payment")
        order["payment_status"] = payment["status"]
        order["refunds"] = payment["refunds"]
        for item in order["items"]:
            product = products[item.pop("product_id")]
            item["product_name"] = product["product_name"]
            item["category"] = product["category"]
        customer["orders"].append(order)
    return fixture
