# agent.py
# This is the brain of our support agent.
# It wires together the LLM, tools, and graph into one working agent.

import os
from dotenv import load_dotenv

# LangGraph imports — the graph builder and special start/end markers
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState

# LangChain imports — the tool runner and Groq LLM
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_groq import ChatGroq

# Our 3 tools from tools.py
from tools import tools

# -------------------------------------------------------
# Load environment variables from .env file
# -------------------------------------------------------
load_dotenv()

# -------------------------------------------------------
# PART 1 — Set up the LLM and bind tools to it
# -------------------------------------------------------

# Connect to Groq's free LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,   # 0 = focused answers, not creative/random
    api_key=os.getenv("GROQ_API_KEY")
)

# Bind tools to the LLM
# This tells the LLM: "you have access to these tools, use them when needed"
llm_with_tools = llm.bind_tools(tools)

# -------------------------------------------------------
# PART 2 — Agent Node
# This is a function that:
#   1. Takes the current state (conversation so far)
#   2. Sends it to the LLM
#   3. Gets back a decision (reply OR tool call)
# -------------------------------------------------------

# This is our system prompt — it gives the agent its identity and rules
SYSTEM_PROMPT = """You are a helpful customer support agent for an online store.

You have access to these tools:
- lookup_order: use when customer asks about order status or delivery
- search_faq: use when customer asks about returns, shipping, payments, or policies  
- escalate_to_human: use when the customer is very frustrated or the issue is too complex

Always be polite and helpful. If you can solve it with a tool, use the tool.
If you cannot help, escalate to a human agent."""


def agent_node(state: MessagesState):
    """
    The agent node — the LLM's turn to think and decide.
    state contains the full conversation history as a list of messages.
    """
    # Add the system prompt at the beginning of every call
    # so the LLM always remembers who it is and what it can do
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

    # Call the LLM — it reads the full conversation and decides:
    # either reply directly OR call one of the tools
    response = llm_with_tools.invoke(messages)

    # Return the response — LangGraph automatically adds it to state["messages"]
    return {"messages": [response]}


# -------------------------------------------------------
# PART 3 — Tools Node
# LangGraph's built-in ToolNode handles this automatically.
# It looks at what tool the LLM chose, runs it, and
# returns the result back into the state.
# -------------------------------------------------------
tools_node = ToolNode(tools)


# -------------------------------------------------------
# PART 4 — Build and wire the graph
# -------------------------------------------------------

# Create a new graph — MessagesState means the shared state
# is a list of messages (the conversation history)
graph_builder = StateGraph(MessagesState)

# Add our two nodes to the graph
graph_builder.add_node("agent", agent_node)   # the LLM thinking node
graph_builder.add_node("tools", tools_node)   # the tool execution node

# Wire the edges — these define the flow
# START → agent (always begin with the agent thinking)
graph_builder.add_edge(START, "agent")

# agent → conditional edge (did the LLM want to call a tool?)
# tools_condition is a built-in LangGraph function that checks this automatically
graph_builder.add_conditional_edges("agent", tools_condition)

# tools → agent (after running a tool, go back to agent to think again)
graph_builder.add_edge("tools", "agent")

# Compile the graph into a runnable app
agent = graph_builder.compile()