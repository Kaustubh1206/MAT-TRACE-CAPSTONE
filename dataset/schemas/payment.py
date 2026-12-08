"""Payment references and states for the synthetic orders."""
from typing import Literal

from pydantic import BaseModel

from .common import Text


PaymentStatus = Literal["pending", "paid", "refunded"]


class RetailPayment(BaseModel):
    payment_id: Text
    order_id: Text
    status: PaymentStatus
