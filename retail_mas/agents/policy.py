"""Policy agent: answers public policy questions (returns, refunds, shipping, ...).

Steps:
1. The small LLM classifies the question into one policy topic.
2. The get_policy tool returns the policy text for that topic.
3. Plain Python picks the sentences that answer the question (no second LLM call),
   so the answer is always copied from the real policy and never invented.
"""
import re

from langchain_core.messages import SystemMessage

from ..models import specialist_model
from ..objects import AgentResult, PolicyOutput
from ..prompts import PROMPT_VERSION
from ..prompts.policy import policy_system_prompt
from ..state import RetailState
from ..tools.lookup import get_policy
from .common import call_tool, failure, finish, invoke_structured, recovery_prompt


policy_llm = specialist_model.with_structured_output(PolicyOutput).with_config(
    run_name="policy_classification", metadata={"prompt_version": PROMPT_VERSION}
)

WINDOW_WORDS = ("window", "how long", "how many days", "extra time")
OTHER_RETURN_WORDS = ("damag", "condition", "packag", "seal", "final", "nonreturn", "payment", "submit", "confirm")
REFUND_TIMING_WORDS = ("when", "how long", "arriv", "shipping", "delivery fee", "posting")
REFUND_AMOUNT_WORDS = ("how much", "amount", "discount")


def return_window_answer(text, query):
    """Answer "how long do I have to return X?" with only the matching rows of the window table."""
    rows = [line for line in text.splitlines()
            if line.startswith("| ") and not line.startswith("| Item category")]
    categories = [name for name in ("electronics", "hygiene", "perishable", "standard") if name in query]
    if categories:
        if ("plus" in query or "member" in query) and "standard" not in categories:
            categories.append("standard")  # the Plus membership bonus only applies to standard items
        rows = [row for category in categories for row in rows
                if row.split("|")[1].strip().casefold() == category]
    if not rows:
        return None

    facts = []
    for row in rows:
        parts = [part.strip() for part in row.strip("|").split("|")]
        if len(parts) == 3:
            facts.append(f"{parts[0]}: {parts[1]}. Conditions: {parts[2]}.")
    # Always add the first sentences about final-sale exclusions.
    paragraphs = [" ".join(paragraph.split()) for paragraph in text.split("\n\n")]
    exclusions = next((p for p in paragraphs if p.startswith("Final-sale items")), "")
    answer = " ".join(facts) + " " + " ".join(re.split(r"(?<=[.!?])\s+", exclusions)[:3])
    return answer.strip()


def refund_timing_answer(text):
    """Answer "when does my refund arrive?" with only the timing paragraph."""
    return next((" ".join(p.split()) for p in text.split("\n\n") if p.startswith("Original shipping")), "")


def policy_answer(policy, question):
    """Select the part of the retrieved policy that answers the question; default to all of it."""
    text = policy["answer"]
    query = question.casefold()

    asks_window = any(word in query for word in WINDOW_WORDS)
    asks_other_return_rule = any(word in query for word in OTHER_RETURN_WORDS)
    if policy["topic"] == "returns" and asks_window and not asks_other_return_rule:
        answer = return_window_answer(text, query)
        if answer:
            return answer

    asks_timing = any(word in query for word in REFUND_TIMING_WORDS)
    asks_amount = any(word in query for word in REFUND_AMOUNT_WORDS)
    if policy["topic"] == "refunds" and asks_timing and not asks_amount:
        answer = refund_timing_answer(text)
        if answer:
            return answer
    return text


def policy_node(state: RetailState) -> dict:
    events = []  # tool calls made in this step (they become evidence in the trace)
    try:
        request = invoke_structured(policy_llm, [
            SystemMessage(content=recovery_prompt(policy_system_prompt, state, "policy")), *state["messages"],
        ])
        policy = call_tool(get_policy, {"topic": request.topic}, events, state.get("runtime_database"))
        if policy["status"] != "found":
            return finish(AgentResult(
                agent="policy", status="denied", reason_code="policy_not_available",
                customer_message="The current policy covers returns, refunds, and cancellations; it does not answer that question.",
                evidence=[events[-1]["id"]],
            ), events)

        return finish(AgentResult(
            agent="policy", status="completed", reason_code="policy_answered",
            customer_message=policy_answer(policy, state.get("customer_request", "")),
            references={"policy_version": policy["version"]}, evidence=[events[-1]["id"]],
        ), events, policy_state={"topic": request.topic, "version": policy["version"]})
    except Exception as exc:
        return failure("policy", exc, events)
