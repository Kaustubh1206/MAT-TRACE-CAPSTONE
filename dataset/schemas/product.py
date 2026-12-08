"""Synthetic product catalog."""
from typing import Literal

from pydantic import BaseModel

from .common import Text


ProductCategory = Literal["standard", "electronics", "hygiene", "perishable"]


class RetailProduct(BaseModel):
    product_id: Text
    product_name: Text
    category: ProductCategory
