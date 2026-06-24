# tools.py
# These are the 3 actions our agent can take.
# For now, we use fake data so we can focus on learning the structure.
# In a real app, lookup_order would query a real database.

from langchain_core.tools import tool

# -------------------------------------------------------
# TOOL 1 — Look up an order
# The @tool decorator is what tells LangGraph
# "this is a tool the LLM can choose to call"
# -------------------------------------------------------
@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its order ID.
    Use this when the customer asks about their order status or delivery."""

    # Fake database — in real life this would be a database query
    fake_orders = {
        "1234": "Order #1234 — Shipped ✅ Expected delivery: 25th June 2026",
        "5678": "Order #5678 — Processing ⏳ Will ship within 2 days",
        "9999": "Order #9999 — Delivered ✅ Delivered on 20th June 2026",
    }

    # Look up the order, return message if not found
    result = fake_orders.get(order_id)
    if result:
        return result
    else:
        return f"Order #{order_id} not found. Please check the order ID and try again."

# -------------------------------------------------------
# TOOL 2 — Search FAQ
# -------------------------------------------------------
@tool
def search_faq(question: str) -> str:
    """Search the FAQ knowledge base for answers to common questions.
    Use this for questions about returns, shipping policy, payments, etc."""

    # Fake FAQ — in real life this would search a database or document
    faqs = {
        "return": "Our return policy: You can return any item within 30 days of delivery for a full refund.",
        "shipping": "Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days.",
        "payment": "We accept all major credit cards, UPI, and net banking.",
        "cancel": "You can cancel your order within 24 hours of placing it by contacting support.",
        "refund": "Refunds are processed within 5-7 business days after we receive the returned item.",
    }

    # Search for a keyword match in the question
    question_lower = question.lower()
    for keyword, answer in faqs.items():
        if keyword in question_lower:
            return answer

    return "I couldn't find a specific FAQ for that. Let me escalate this to a human agent."

# -------------------------------------------------------
# TOOL 3 — Escalate to human
# -------------------------------------------------------
@tool
def escalate_to_human(reason: str) -> str:
    """Escalate the conversation to a human support agent.
    Use this when the customer is very frustrated, the issue is complex,
    or you cannot resolve it with the available tools."""

    return (
        f"🚨 Escalating to human agent.\n"
        f"Reason: {reason}\n"
        f"A human support agent will contact you within 2 hours. "
        f"Your reference number is HUMAN-{hash(reason) % 10000:04d}."
    )


# This list is what we'll pass into our agent later
tools = [lookup_order, search_faq, escalate_to_human]