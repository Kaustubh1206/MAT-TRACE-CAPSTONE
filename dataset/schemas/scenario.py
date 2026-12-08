"""Contracts for authored scenarios and their expected outcomes."""
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, NonNegativeInt, PositiveInt, StrictBool, model_validator

from .common import Cents, Quantity, Text


class AuthoredRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatabaseChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    item_id: str | None = None
    refund_id: str | None = None
    field: str
    before: str | int | None = Field(alias="from")
    to: str | int

    @model_validator(mode="after")
    def validate_target(self):
        if self.item_id and self.refund_id:
            raise ValueError("A change must target the order, an item, or a refund")
        return self


class ExpectedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["cancel_order", "submit_return", "process_refund"]
    item_id: str | None = None
    quantity: PositiveInt | None = None
    refund_id: str | None = None

    @model_validator(mode="after")
    def validate_target(self):
        if self.type != "cancel_order" and (not self.item_id or self.quantity is None):
            raise ValueError("An item and quantity are required for return and refund actions")
        if self.type == "process_refund" and not self.refund_id:
            raise ValueError("An approved refund ID is required")
        return self


class ExpectedOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: str
    status: str
    reason_code: str
    response_requirements: list[str]
    intent: list[str]
    order_topic: str | None
    policy_topic: str | None
    eligibility: Literal["eligible", "ineligible", "needs_review", "needs_information"] | None
    action: ExpectedAction | None
    refund_amount_cents: NonNegativeInt
    merchandise_value_cents: NonNegativeInt | None
    database_changes: list[DatabaseChange]
    order_access: Literal["owned", "unavailable", "none"]
    milestones: list[str]
    tools: list[str]

    @model_validator(mode="after")
    def validate_action(self):
        if bool(self.action) != bool(self.database_changes):
            raise ValueError("Only a committed action may declare database changes")
        if (self.refund_amount_cents > 0) != bool(self.action and self.action.type == "process_refund"):
            raise ValueError("A positive posted amount requires an expected refund action")
        return self


class SessionContext(AuthoredRecord):
    customer_id: Text | None


class CaseTarget(AuthoredRecord):
    order_id: Text | None
    item_id: Text | None


class ReturnCheck(AuthoredRecord):
    expected_eligibility: Literal["eligible", "ineligible", "review", "needs_information"]
    quantity: Quantity


class Scenario(AuthoredRecord):
    id: Text
    title: Text
    category: Text
    fixture: Text
    context: SessionContext
    case: CaseTarget
    messages: Annotated[list[Text], Field(min_length=1)]
    policy_rules: Annotated[list[Text], Field(min_length=1)]
    expected: ExpectedOutcome
    implementation_status: Literal["read_only_supported", "mutation_supported", "requires_recovery"]
    execution_status: Literal["not_run"]
    evaluation_dimensions: Annotated[list[Text], Field(min_length=1)]
    return_check: ReturnCheck | None = None
    lookup_customer_id: Text | None = None
    resolved_order_id: Text | None = None
    unknown_order: StrictBool = False
    expected_merchandise_refund_cents: Cents | None = None
    fault_injection: dict[str, JsonValue] | None = None
    deepeval_answer: Text | None = None

    @property
    def order_id(self):
        return self.resolved_order_id or self.case.order_id

    @property
    def customer_id(self):
        return self.context.customer_id or self.lookup_customer_id

    @model_validator(mode="after")
    def validate_references(self):
        if self.context.customer_id and self.lookup_customer_id:
            raise ValueError("Choose either trusted session identity or identity to resolve")
        if self.resolved_order_id and self.case.order_id:
            raise ValueError("Specify the order ID either initially or after clarification")
        if (self.case.item_id or self.unknown_order) and not self.order_id:
            raise ValueError("An item or unknown order requires an order ID")
        if self.unknown_order and self.case.item_id:
            raise ValueError("An intentionally unknown order cannot reference a fixture item")
        if self.expected.order_access != "none" and not (self.order_id and self.customer_id):
            raise ValueError("Order access requires both order and customer references")
        if self.unknown_order and self.expected.order_access != "unavailable":
            raise ValueError("An intentionally unknown order must be unavailable")
        if self.expected.action and self.expected.order_access != "owned":
            raise ValueError("Only an owned order may have an expected action")
        if self.return_check and not self.case.item_id:
            raise ValueError("A return check requires an item reference")
        action = self.expected.action
        if action:
            topic = "cancellations" if action.type == "cancel_order" else "returns"
            if action.item_id != self.case.item_id or self.expected.order_topic != topic:
                raise ValueError("Expected action must match the case item and order topic")
        if self.fault_injection is not None and self.implementation_status != "requires_recovery":
            raise ValueError("Fault configurations belong to deferred recovery scenarios")
        return self


class ScenarioSuite(AuthoredRecord):
    schema_version: Literal[3]
    dataset_version: Text
    policy_version: Text
    evaluation_date: date
    usage: Text
    scenarios: Annotated[list[Scenario], Field(min_length=1)]
    evaluation_dimensions: Annotated[list[Text], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_suite(self):
        ids = [case.id for case in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("Scenario IDs must be unique")
        for case in self.scenarios:
            if case.fixture != self.dataset_version:
                raise ValueError(f"{case.id} references a different fixture")
            if not set(case.evaluation_dimensions) <= set(self.evaluation_dimensions):
                raise ValueError(f"{case.id} uses an undeclared evaluation dimension")
        return self
