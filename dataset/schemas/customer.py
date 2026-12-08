"""Customer records in the projected retail fixture."""
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from .common import Membership, Text
from .order import RetailOrder


class RetailCustomer(BaseModel):
    customer_id: Text
    name: Text
    email: Annotated[str, StringConstraints(pattern=r"^[^\s@]+@example\.com$")]
    member_tier: Membership
    member_since: date
    timezone: Text
    orders: list[RetailOrder]


class RetailFixture(BaseModel):
    schema_version: Literal[2]
    dataset_version: Text
    policy_version: Text
    fictional: Literal[True]
    evaluation_date: date
    evaluation_timezone: Text
    currency: Literal["USD"]
    customers: Annotated[list[RetailCustomer], Field(min_length=1)]
