"""
Build Your First AI Agent in Python (No Framework)
Azure OpenAI + tool calling | Tech Stack Learning
"""
import ast
import json
import operator
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from openai import AzureOpenAI

# ----------------------------------------------------------------
# STEP 1: Connect to Azure OpenAI
# ----------------------------------------------------------------
load_dotenv()

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
)
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]  # deployment name, NOT model name


# ----------------------------------------------------------------
# STEP 2: Tools = plain Python functions
# ----------------------------------------------------------------
def get_current_time(timezone: str = "Asia/Kolkata") -> str:
    """Return the current date and time in an IANA timezone."""
    try:
        now = datetime.now(ZoneInfo(timezone))
        return now.strftime("%A, %d %B %Y, %I:%M %p") + f" ({timezone})"
    except Exception:
        return f"Error: unknown timezone '{timezone}'. Use names like Asia/Tokyo."


# Safe math: parse the expression instead of using eval()
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp):
        return OPERATORS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a math expression such as '2450 * 0.18'."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


def get_weather(city: str) -> str:
    """Current weather for a city using the free Open-Meteo API (no key)."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        ).json()
        if not geo.get("results"):
            return f"Error: city '{city}' not found."
        place = geo["results"][0]
        current = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
            timeout=10,
        ).json()["current"]
        return json.dumps(
            {
                "city": place["name"],
                "country": place.get("country"),
                "temperature_c": current["temperature_2m"],
                "humidity_percent": current["relative_humidity_2m"],
                "wind_kmh": current["wind_speed_10m"],
            }
        )
    except Exception as e:
        return f"Error: could not fetch weather ({e})"


# Tell the model what tools exist (JSON schema)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time in a timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone, e.g. Asia/Kolkata, America/New_York",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression exactly. Use for any arithmetic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression, e.g. '2450 * 0.18'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Bengaluru"}
                },
                "required": ["city"],
            },
        },
    },
]

# Name -> function lookup, so we can run whatever the model asks for
AVAILABLE_TOOLS = {
    "get_current_time": get_current_time,
    "calculator": calculator,
    "get_weather": get_weather,
}

# ----------------------------------------------------------------
# STEP 3: The agent loop
# ----------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use tools for live data (time, weather) and "
    "for any arithmetic. If a tool returns an error, say so honestly. "
    "Never invent weather or time."
)
MAX_STEPS = 6  # guardrail: never loop forever


def run_agent(messages: list) -> str:
    for step in range(1, MAX_STEPS + 1):
        # 1) Ask the model what to do next
        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        messages.append(msg)

        # 2) No tool requested -> this is the final answer
        if not msg.tool_calls:
            return msg.content or ""

        # 3) Model asked for tools -> run them, feed results back
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            print(f"  [step {step}] tool call -> {name}({args})")

            if name not in AVAILABLE_TOOLS:
                result = f"Error: unknown tool '{name}'"
            else:
                try:
                    result = AVAILABLE_TOOLS[name](**args)
                except Exception as e:
                    result = f"Error running {name}: {e}"
            print(f"  [step {step}] result    <- {result}")

            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": str(result)}
            )

    return "I could not finish within the step limit. Please try a simpler request."


# ----------------------------------------------------------------
# STEP 4: Chat loop with memory (the messages list IS the memory)
# ----------------------------------------------------------------
def main():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("AI Agent ready. Type 'exit' to quit.\n")
    while True:
        user_input = input("You > ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        messages.append({"role": "user", "content": user_input})
        answer = run_agent(messages)
        print(f"\nAgent > {answer}\n")


if __name__ == "__main__":
    main()
