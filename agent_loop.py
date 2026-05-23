"""
A minimal agent, ~60 lines of real code.

WHAT THIS IS:
  A Python script that talks to Claude in a loop. Claude can ask to use
  two tools (a calculator and a web fetcher). When Claude asks, our code
  runs the tool and slides the result back. Repeat until Claude is done.

HOW TO RUN:
  1. pip install anthropic
  2. Get an API key from https://console.anthropic.com
  3. In your terminal:  export ANTHROPIC_API_KEY=sk-ant-...
  4. python agent_loop.py
"""

import anthropic            # ← the SDK: a tidy box of code for talking to Claude
import urllib.request       # Python's built-in "fetch a webpage" library

# ─────────────────────────────────────────────────────────────────────────────
# 1. THE CLIENT
# ─────────────────────────────────────────────────────────────────────────────
# `client` is our connection to Claude through the API.
# Think of it as the mail slot under the door.

client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from your environment
MODEL = "claude-sonnet-4-5"      # which version of Claude to talk to


# ─────────────────────────────────────────────────────────────────────────────
# 2. THE TOOLS
# ─────────────────────────────────────────────────────────────────────────────
# A "tool" is just a normal Python function. Claude can't run code itself;
# it can only ask US to run these for it.

def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression like '2 * (3 + 4)'."""
    # eval() is dangerous in real apps — fine for a learning toy.
    return str(eval(expression, {"__builtins__": {}}, {}))

def fetch_url(url: str) -> str:
    """Download a webpage and return the first 4000 characters."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode("utf-8", errors="replace")[:4000]


# ─────────────────────────────────────────────────────────────────────────────
# 3. THE TOOL DESCRIPTIONS
# ─────────────────────────────────────────────────────────────────────────────
# Claude can't read our Python code. We have to *describe* each tool in a
# dictionary so Claude knows it exists and what arguments to send.
# This is the bridge between Claude's "I want to use a tool" decision and
# our actual function.

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression. Use for any math.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '2 * (3 + 4)'"}
            },
            "required": ["expression"],
        },
    },
    {
        "name": "fetch_url",
        "description": "Fetch the contents of a web page. Use to read live web content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL including https://"}
            },
            "required": ["url"],
        },
    },
]

# A lookup table so we can call the right Python function by name.
TOOL_FUNCTIONS = {"calculator": calculator, "fetch_url": fetch_url}


# ─────────────────────────────────────────────────────────────────────────────
# 4. THE LOOP  (this is the actual agent)
# ─────────────────────────────────────────────────────────────────────────────
# The whole agent idea is right here:
#   - send the conversation to Claude
#   - if Claude asks for tools, run them, add results to the conversation
#   - if Claude says "I'm done," return the answer
#   - otherwise, loop

def run_agent(user_message: str, max_turns: int = 10) -> str:

    # `messages` is the running transcript. Every dict is one turn.
    # We start with just the user's question.
    messages = [{"role": "user", "content": user_message}]

    for turn in range(max_turns):
        print(f"\n--- turn {turn} ---")

        # (a) Ask Claude what to do next.
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            tools=TOOLS,           # ← tell Claude what tools exist
            messages=messages,     # ← the whole conversation so far
        )

        # (b) Record Claude's reply in the transcript.
        messages.append({"role": "assistant", "content": response.content})

        # (c) Is Claude finished? If so, return the final text.
        if response.stop_reason == "end_turn":
            text = "\n".join(b.text for b in response.content if b.type == "text")
            return text

        # (d) Otherwise Claude wants tools. Run each one and collect results.
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  Claude asked for: {block.name}({block.input})")
                try:
                    result = TOOL_FUNCTIONS[block.name](**block.input)
                except Exception as e:
                    result = f"ERROR: {e}"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,   # links result to the request
                    "content": result,
                })

        # (e) Slide the tool results back under the door as the next "user" turn.
        #     (Tool results are sent in the user role — quirk of the API.)
        messages.append({"role": "user", "content": tool_results})

    return "Hit max turns without finishing."


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRY IT
# ─────────────────────────────────────────────────────────────────────────────
# Each of these will exercise the loop differently. Uncomment one at a time
# and watch the "turn" printouts to see what Claude chose to do.

if __name__ == "__main__":

    # Easy: one tool, one turn.
    question = "What is 17 * 234 + 9?"

    # Medium: needs the web tool, then probably summarizes.
    # question = "Fetch https://en.wikipedia.org/wiki/Otter and tell me one fact."

    # Harder: probably uses both tools.
    # question = ("Fetch https://en.wikipedia.org/wiki/Mount_Everest, find its "                 "height in metres, and tell me how many times taller it is than "
    # "the CN Tower (553 m).")

    print(f"\nQUESTION: {question}")
    answer = run_agent(question)
    print(f"\nFINAL ANSWER:\n{answer}")
