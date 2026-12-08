"""Identity agent: finds the customer from a full name or an email address.

An email typed on its own is used directly; otherwise the small LLM extracts name/email from
the messages. Only the identify_customer tool decides whether exactly one customer matches.
"""
import re

from langchain_core.messages import HumanMessage, SystemMessage

from ..models import specialist_model
from ..objects import AgentResult, IdentityOutput
from ..prompts import PROMPT_VERSION
from ..prompts.identity import identity_system_prompt
from ..state import RetailState
from ..tools.lookup import identify_customer
from .common import EMAIL, call_lookup, failure, finish, invoke_structured, recovery_prompt


identity_llm = specialist_model.with_structured_output(IdentityOutput).with_config(
    run_name="identity_extraction", metadata={"prompt_version": PROMPT_VERSION}
)
NAME_PART = r"[^\W\d_]+(?:['’-][^\W\d_]+)*"
INTRODUCED_NAME = re.compile(
    rf"(?:^|[.!?]\s+)my name is ({NAME_PART}(?:[ \t]+{NAME_PART}){{1,3}})(?=[.!?](?:\s|$)|$)",
    re.IGNORECASE,
)


def identity_node(state: RetailState) -> dict:
    events = []
    try:
        human_messages = [message for message in state["messages"]
                          if isinstance(message, HumanMessage) and isinstance(message.content, str)]
        # A correction replaces earlier lookup inputs instead of combining stale data.
        inputs = human_messages[-1:] if state.get("pending_agent") == "identity" else human_messages
        email_message = next((message for message in reversed(inputs) if EMAIL.search(message.content)), None)
        email = EMAIL.search(email_message.content).group() if email_message else None
        introduced = INTRODUCED_NAME.search(inputs[-1].content.strip()) if inputs and not email else None
        if email_message and EMAIL.fullmatch(email_message.content.strip(" <>")):
            identity = {"name": None, "email": email}
        else:
            lookup = invoke_structured(identity_llm, [
                SystemMessage(content=recovery_prompt(identity_system_prompt, state, "identity")), *inputs,
            ])
            # Explicit email wins over omitted/mistyped model extraction. A model
            # name must occur in the input, and alongside that email if both exist.
            name_sources = [email_message] if email_message else inputs
            name = introduced.group(1) if introduced else lookup.name
            if not name or not any(name.casefold() in message.content.casefold() for message in name_sources):
                name = None
            identity = {"name": name, "email": email}
        found = call_lookup(identify_customer, identity, events, state.get("runtime_database"),
                            state=state, agent="identity")
        if found["status"] != "matched":
            question = ("Please provide your full name or email address."
                        if found["status"] == "missing_information" else
                        "I could not identify a unique customer. Please provide your email or correct full name.")
            return finish(AgentResult(
                agent="identity", status="needs_information", reason_code=found["status"],
                customer_message=question, question=question, evidence=[events[-1]["id"]],
            ), events, identity_state={**identity, "customer_id": None})
        return finish(AgentResult(
            agent="identity", status="completed", reason_code="customer_identified",
            customer_message="I found your customer record.",
            references={"customer_id": found["customer_id"]}, evidence=[events[-1]["id"]],
        ), events, identity_state={**identity, "customer_id": found["customer_id"]})
    except Exception as exc:
        return failure("identity", exc, events)
