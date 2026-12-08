"""Field types common to the dataset contracts."""
from typing import Annotated, Literal

from pydantic import Field, StringConstraints


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Cents = Annotated[int, Field(strict=True, ge=0)]
Quantity = Annotated[int, Field(strict=True, gt=0)]
Membership = Literal["standard", "plus"]
