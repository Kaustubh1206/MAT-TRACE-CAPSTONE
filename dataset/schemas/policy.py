"""Versioned public retail policy sections."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .common import Text


class RetailPolicies(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Text
    sections: Annotated[dict[Text, Text], Field(min_length=1)]
