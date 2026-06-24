# main.py
# This is the entry point of our agent.
# Run this file to start chatting with your customer support agent.

from langchain_core.messages import HumanMessage
from agent import agent

def chat():
    """
    A simple chat loop.
    - You type a message
    - The agent thinks, maybe uses a tool, then replies
    - Repeat until you type 'quit'
    """

    print("=" * 50)
    print("🤖 Customer Support Agent")
    print("=" * 50)
    print("Type your question and press Enter.")
    print("Type 'quit' to exit.\n")

    # This list holds the full conversation history
    # It grows with every message — this is how the agent remembers
    conversation_history = []

    while True:

        # Step 1 — Get your message
        user_input = input("You: ").strip()

        # Exit if user types quit
        if user_input.lower() in ["quit", "exit", "bye"]:
            print("Agent: Thank you for contacting support. Goodbye! 👋")
            break

        # Skip empty messages
        if not user_input:
            continue

        # Step 2 — Add your message to conversation history
        conversation_history.append(HumanMessage(content=user_input))

        # Step 3 — Send full conversation to the agent graph
        # The agent will think, use tools if needed, and reply
        print("\nAgent: ", end="", flush=True)

        result = agent.invoke(
            {"messages": conversation_history}
        )

        # Step 4 — Extract the agent's final reply
        # result["messages"] contains the full conversation including tool calls
        # The last message is always the agent's final reply to you
        final_reply = result["messages"][-1].content
        print(final_reply)
        print()

        # Step 5 — Update conversation history with ALL new messages
        # This includes tool calls and tool results — so agent remembers everything
        conversation_history = result["messages"]

# Run the chat when this file is executed
if __name__ == "__main__":
    chat()