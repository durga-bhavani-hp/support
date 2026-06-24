# app.py
# The web UI for our customer support agent.
# Run with: streamlit run app.py

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from agent import agent

# -------------------------------------------------------
# PAGE CONFIGURATION
# This must be the very first Streamlit command
# -------------------------------------------------------
st.set_page_config(
    page_title="Customer Support Agent",
    page_icon="🤖",
    layout="centered"
)

# -------------------------------------------------------
# HEADER
# -------------------------------------------------------
st.title("🤖 Customer Support Agent")
st.caption("Powered by LangGraph + Groq (free!)")
st.divider()

# -------------------------------------------------------
# SESSION STATE — this is Streamlit's memory
# Every time you send a message, Streamlit reruns the
# whole script from top to bottom. Session state lets
# us remember the conversation across those reruns.
# -------------------------------------------------------
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "chat_display" not in st.session_state:
    st.session_state.chat_display = []

# -------------------------------------------------------
# DISPLAY CHAT HISTORY
# Loop through all past messages and display them
# as chat bubbles — user on right, agent on left
# -------------------------------------------------------
for message in st.session_state.chat_display:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# -------------------------------------------------------
# CHAT INPUT BOX
# st.chat_input shows the input bar at the bottom.
# It returns the user's text when they press Enter.
# -------------------------------------------------------
user_input = st.chat_input("Type your message here...")

if user_input:

    # Step 1 — Show user message immediately as a bubble
    with st.chat_message("user"):
        st.write(user_input)

    # Step 2 — Save to display history
    st.session_state.chat_display.append({
        "role": "user",
        "content": user_input
    })

    # Step 3 — Add to conversation history for the agent
    st.session_state.conversation_history.append(
        HumanMessage(content=user_input)
    )

    # Step 4 — Show a spinner while agent is thinking
    with st.spinner("Agent is thinking..."):

        # Send full conversation to the agent
        result = agent.invoke(
            {"messages": st.session_state.conversation_history}
        )

        # Get the final reply
        final_reply = result["messages"][-1].content

        # Update conversation history with everything
        # (including tool calls and results)
        st.session_state.conversation_history = result["messages"]

    # Step 5 — Show agent reply as a chat bubble
    with st.chat_message("assistant"):
        st.write(final_reply)

    # Step 6 — Save agent reply to display history
    st.session_state.chat_display.append({
        "role": "assistant",
        "content": final_reply
    })

# -------------------------------------------------------
# SIDEBAR — helpful info and controls
# -------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.write("This agent can help you with:")
    st.write("✅ Order status lookup")
    st.write("✅ Return & shipping policies")
    st.write("✅ Escalation to human agent")

    st.divider()

    st.header("🧪 Try these")
    st.code("Where is my order 1234?")
    st.code("What is your return policy?")
    st.code("I am very frustrated!")
    st.code("What about order 5678?")

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.conversation_history = []
        st.session_state.chat_display = []
        st.rerun()