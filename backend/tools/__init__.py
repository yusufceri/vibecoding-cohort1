import math
import random
from datetime import datetime

# TOOL_DEFINITIONS: schemas sent to the OpenAI API so the model knows what tools exist and how to call them.
# TOOL_FUNCTIONS: the actual Python implementations, keyed by tool name, called by the agent loop.

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Returns the current date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluates a simple math expression. Example: '2 + 3 * 4'",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Returns weather information for a given city (simulated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get weather for",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_words",
            "description": "Counts the number of words in the given text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to count words in",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reverse_text",
            "description": "Reverses the given text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to reverse",
                    },
                },
                "required": ["text"],
            },
        },
    },
]

# Possible weather conditions returned at random by get_weather.
_CONDITIONS = ["Sunny", "Partly cloudy", "Cloudy", "Rainy", "Clear", "Windy", "Foggy", "Stormy"]


def _get_datetime() -> str:
    # Returns the current local date and time as a formatted string.
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


def _calculate(expression: str) -> str:
    # Safely evaluates a math expression using a character whitelist to block arbitrary code.
    # sqrt and pi are exposed so the model can use them without importing anything.
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: Invalid character. Only numbers and +, -, *, /, (, ) are allowed."
    try:
        result = eval(expression, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi})
        return str(result)
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error: {e}"


def _get_weather(city: str) -> str:
    # Returns simulated weather for any city using random values.
    # Temperature range: -5°C to 40°C. Humidity range: 20% to 95%.
    city = city.strip()
    temp = random.randint(-5, 40)
    humidity = random.randint(20, 95)
    condition = random.choice(_CONDITIONS)
    return (
        f"{city.title()} weather: {condition}, "
        f"Temperature: {temp}°C, Humidity: {humidity}%"
    )


def _count_words(text: str) -> str:
    # Splits on whitespace and returns the total word count.
    count = len(text.split())
    return f"Word count: {count}"


def _reverse_text(text: str) -> str:
    # Reverses the full string character by character using a slice.
    return text[::-1]


# Maps tool names (as the model calls them) to their Python implementations.
# The agent loop looks up the tool name here and passes the parsed args dict.
TOOL_FUNCTIONS = {
    "get_datetime": lambda a: _get_datetime(),
    "calculate": lambda a: _calculate(a["expression"]),
    "get_weather": lambda a: _get_weather(a["city"]),
    "count_words": lambda a: _count_words(a["text"]),
    "reverse_text": lambda a: _reverse_text(a["text"]),
}
