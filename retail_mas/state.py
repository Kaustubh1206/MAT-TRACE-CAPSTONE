"""The shared state that flows through the graph. Every agent reads it and returns updates.

Fields marked Annotated[list, add] are histories: LangGraph appends new entries instead of replacing.
"""
from operator import add
from typing import Annotated, NotRequired

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict

from .objects import AgentName, Intent, OrderTopic
from .recovery import RecoveryFeedback


class IdentityState(TypedDict, total=False):
    name: str | None
    email: str | None
    customer_id: str | None  # Set only by a successful dataset lookup.


class OrderState(TypedDict, total=False):
    topic: OrderTopic
    model_topic: OrderTopic
    topic_source: str
    record: dict
    eligibility: dict
    execution: dict


class PolicyState(TypedDict, total=False):
    topic: str
    version: str


class RetailInput(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: NotRequired[str | None]  # Conversational ID; not used for authorization.
    verified_user_id: NotRequired[str | None]  # Optional trusted application session input.
    recovery_feedback: NotRequired[RecoveryFeedback]
    lookup_retry_enabled: NotRequired[bool]


class RetailOutput(RetailInput):
    intent: NotRequired[Intent]
    plan: NotRequired[list[str]]
    customer_request: NotRequired[str]
    order_topic: NotRequired[OrderTopic | None]
    order_id: NotRequired[str | None]
    next_agent: NotRequired[AgentName]
    clarification_question: NotRequired[str | None]
    pending_agent: NotRequired[AgentName | None]  # Continue this node after human input.
    identity_state: NotRequired[IdentityState]
    order_state: NotRequired[OrderState]
    policy_state: NotRequired[PolicyState]
    agent_result: NotRequired[dict | None]
    supervisor_history: Annotated[list[dict], add]
    agent_history: Annotated[list[dict], add]
    tool_history: Annotated[list[dict], add]
    execution_history: Annotated[list[dict], add]


class RetailState(RetailOutput):
    runtime_database: NotRequired[dict]
    pending_action: NotRequired[dict | None]
    execution_id: NotRequired[str]
