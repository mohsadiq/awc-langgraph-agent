import json
import uuid
from datetime import UTC, datetime

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from awc_agent.config import get_settings

# Volume discount tiers from POL-002 (Discount and Pricing Policy)
VOLUME_TIERS = [(25, 0.12), (10, 0.08), (5, 0.05)]


def volume_discount_rate(quantity: int) -> float:
    for min_qty, rate in VOLUME_TIERS:
        if quantity >= min_qty:
            return rate
    return 0.0


def _record(action: str, payload: dict) -> str:
    ref = f"{action[:3].upper()}-{uuid.uuid4().hex[:8].upper()}"
    entry = {"ts": datetime.now(UTC).isoformat(), "ref": ref, "action": action, **payload}
    with get_settings().actions_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return ref


class ReturnRequestArgs(BaseModel):
    order_id: str = Field(pattern=r"^SO\d+$", description="Sales order number, e.g. SO71774")
    line_item: int = Field(ge=1, description="Line item number on the order")
    reason: str = Field(
        default="not specified",
        max_length=500,
        description="The customer's own reason. Leave as 'not specified' if they gave none",
    )


class DiscountQuoteArgs(BaseModel):
    product: str = Field(
        min_length=2, max_length=100, description="Product name exactly as the customer wrote it"
    )
    quantity: int = Field(ge=1, le=1000, description="Number of units")


class EscalationArgs(BaseModel):
    summary: str = Field(min_length=5, max_length=1000, description="Short summary of the issue")


@tool(args_schema=ReturnRequestArgs)
def create_return_request(order_id: str, line_item: int, reason: str = "not specified") -> str:
    """Create a return (RMA) for one line item of a customer's order."""
    ref = _record(
        "return_request", {"order_id": order_id, "line_item": line_item, "reason": reason}
    )
    return f"Return request {ref} created for {order_id}, item {line_item}."


@tool(args_schema=DiscountQuoteArgs)
def quote_discount(product: str, quantity: int) -> str:
    """Quote the volume discount for buying several units of one product."""
    rate = volume_discount_rate(quantity)
    ref = _record("discount_quote", {"product": product, "quantity": quantity, "rate": rate})
    return f"Quote {ref}: {rate:.0%} volume discount on {quantity} x {product} [POL-002]."


@tool(args_schema=EscalationArgs)
def escalate_to_agent(summary: str) -> str:
    """Hand the conversation to a human support agent."""
    ref = _record("escalation", {"summary": summary})
    return f"Escalation {ref} created. A support agent will contact you."


ACTION_TOOLS = [create_return_request, quote_discount, escalate_to_agent]
