"""Pre-existing refund transactions in the synthetic fixture."""
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .common import Quantity, Text


class HistoricalRefund(BaseModel):
    refund_id: Text
    item_id: Text | None
    quantity: Quantity | None
    amount_cents: Annotated[int, Field(strict=True, gt=0)]
    status: Literal["approved", "posted"]
    approved_on: date
    payment_method: Literal["original_payment_method"]


class HistoricalTransaction(HistoricalRefund):
    payment_id: Text
