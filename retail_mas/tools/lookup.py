"""Read-only retail tools: identify a customer, read an order, read a policy section.

Every run works on its own in-memory copy of the dataset ("runtime database"), so the
JSON files in data/retail_v3 are never changed by the agents.
"""
from copy import deepcopy
from datetime import date

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from dataset.fixture import load_fixture
from dataset.paths import resolve_dataset_paths
from dataset.utils.file_utils import read_json

# Which policy sections answer each public policy topic (see data/retail_v3/policies/policies.json).
POLICY_SECTIONS = {
    "returns": ["P4", "P5", "P6"],
    "refunds": ["P7"],
    "cancellations": ["P9"],
    "shipping": ["P8"],
    "identification": ["P2"],
}


def load_database(dataset_paths=None):
    """Load a fresh copy of customers, orders and policies, with an empty transaction ledger."""
    paths = dataset_paths or resolve_dataset_paths()
    database = load_fixture(paths.database)
    date.fromisoformat(database["evaluation_date"])  # fail early on a broken fixture date

    policy = read_json(paths.policy)
    if policy["version"] != database["policy_version"]:
        raise ValueError("Policy document and dataset versions differ")
    database["policy_sections"] = policy["sections"]
    database["transactions"] = {}  # actions confirmed during this run, keyed by operation ID
    return database


def runtime_database(config: RunnableConfig | None = None):
    """The database copy the graph passes to a tool call (a fresh one when called directly)."""
    database = (config or {}).get("configurable", {}).get("retail_database")
    return database if database is not None else load_database()


def owned_order(database, customer_id, order_id):
    """Return the order only if it belongs to this customer, otherwise None."""
    for customer in database["customers"]:
        if customer["customer_id"] == customer_id:
            for order in customer["orders"]:
                if order["order_id"] == order_id:
                    return order
    return None


@tool
def identify_customer(name: str | None = None, email: str | None = None,
                      config: RunnableConfig = None) -> dict:
    """Find a unique fictional customer by exact full name or email, ignoring case."""
    name = (name or "").strip().casefold()
    email = (email or "").strip().casefold()
    if not name and not email:
        return {"status": "missing_information"}

    matches = [customer for customer in runtime_database(config)["customers"]
               if (not name or customer["name"].casefold() == name)
               and (not email or customer["email"].casefold() == email)]
    if not matches:
        return {"status": "not_found"}
    if len(matches) > 1:
        return {"status": "ambiguous"}  # e.g. two customers called "Alex Morgan"
    return {"status": "matched", "customer_id": matches[0]["customer_id"]}


@tool
def get_order(customer_id: str, order_id: str, config: RunnableConfig = None) -> dict:
    """Read only an order belonging to the identified customer; otherwise return unavailable."""
    order = owned_order(runtime_database(config), customer_id, order_id)
    if order is None:
        # Same answer for "does not exist" and "belongs to someone else", so nothing leaks.
        return {"status": "unavailable"}
    return {"status": "found", "order": deepcopy(order)}


@tool
def get_policy(topic: str, config: RunnableConfig = None) -> dict:
    """Read the short versioned policy document for an allowed public topic."""
    if topic not in POLICY_SECTIONS:
        return {"status": "unsupported"}
    database = runtime_database(config)
    sections = database["policy_sections"]
    answer = "\n\n".join(rule + " " + sections[rule].strip() for rule in POLICY_SECTIONS[topic])
    return {"status": "found", "version": database["policy_version"], "topic": topic, "answer": answer}
