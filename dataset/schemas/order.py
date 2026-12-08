"""Order, shipment, and purchased item records."""
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictBool

from .common import Cents, Membership, Quantity, Text
from .payment import PaymentStatus
from .product import ProductCategory
from .transaction import HistoricalRefund


class RetailItem(BaseModel):
    item_id: Text
    product_name: Text
    category: ProductCategory
    quantity: Quantity
    unit_price_cents: Cents
    line_discount_cents: Cents
    line_total_cents: Cents
    condition: Literal["unknown", "unused", "tried_on", "used", "damaged"]
    original_packaging: StrictBool | None
    seal: Literal["unknown", "sealed", "opened", "not_applicable"]
    final_sale: StrictBool
    returnable: StrictBool
    returned_quantity: Cents
    pending_return_quantity: Cents
    fulfillment_status: Text
    delivered_on: date | None
    damage_reported_on: date | None


class Shipment(BaseModel):
    shipment_id: Text
    item_ids: Annotated[list[Text], Field(min_length=1)]
    tracking_status: Text
    estimated_delivery_on: date | None


class RetailOrder(BaseModel):
    order_id: Text
    status: Literal["pending", "processing", "shipped", "partially_shipped", "delivered", "cancelled"]
    ordered_on: date
    membership_at_purchase: Membership
    payment_status: PaymentStatus
    currency: Literal["USD"]
    subtotal_cents: Cents
    shipping_cents: Cents
    tax_cents: Cents
    total_cents: Cents
    items: Annotated[list[RetailItem], Field(min_length=1)]
    shipments: list[Shipment]
    refunds: list[HistoricalRefund]
