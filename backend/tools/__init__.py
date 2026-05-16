import math
import random
from datetime import datetime

# TOOL_DEFINITIONS: schemas sent to the OpenAI API so the model knows what tools exist and how to call them.
# TOOL_FUNCTIONS: the actual Python implementations, keyed by tool name, called by the agent loop.

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_review",
            "description": (
                "Analyzes a product review text and returns a structured sentiment evaluation. "
                "Detects customer emotions (joy, satisfaction, frustration, disappointment, anger), "
                "scores the review on a 1–5 star scale, and highlights key positive/negative signals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "review": {
                        "type": "string",
                        "description": "The product review text to analyze",
                    },
                },
                "required": ["review"],
            },
        },
    },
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


# --- analyze_review internals ---

# Words that push the sentiment score up or down.
_POSITIVE_WORDS = {
    "great", "excellent", "amazing", "love", "perfect", "good", "awesome",
    "fantastic", "wonderful", "best", "happy", "satisfied", "recommend",
    "quality", "fast", "easy", "helpful", "beautiful", "comfortable",
    "reliable", "worth", "impressed", "delighted", "nice", "smooth",
    "outstanding", "brilliant", "superb", "flawless", "pleased", "grateful",
    "durable", "sturdy", "accurate", "responsive", "friendly", "efficient",
}

_NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "hate", "worst", "poor", "broken",
    "disappointed", "slow", "difficult", "waste", "useless", "horrible",
    "defective", "cheap", "fake", "refund", "return", "problem", "issue",
    "damaged", "missing", "wrong", "frustrating", "annoying", "disappointing",
    "overpriced", "flimsy", "unreliable", "misleading", "unusable", "faulty",
    "regret", "avoid", "never", "scam", "fraud", "lies",
}

# Each emotion is triggered by its own keyword set.
_EMOTIONS: dict[str, set[str]] = {
    "joy":            {"love", "amazing", "fantastic", "wonderful", "delighted", "thrilled", "excited", "brilliant"},
    "satisfaction":   {"satisfied", "good", "great", "excellent", "recommend", "worth", "quality", "pleased", "happy"},
    "frustration":    {"frustrated", "frustrating", "annoying", "difficult", "problem", "issue", "struggling", "unusable"},
    "disappointment": {"disappointed", "disappointing", "expected", "unfortunately", "sadly", "letdown", "regret", "poor"},
    "anger":          {"hate", "terrible", "awful", "worst", "horrible", "furious", "outraged", "scam", "fraud", "never"},
}

# Negation words that flip the sentiment of the next word.
_NEGATIONS = {"not", "no", "never", "wasn't", "isn't", "aren't", "didn't", "don't", "doesn't", "hardly", "barely"}


def _tokenize(text: str) -> list[str]:
    # Lowercase and strip punctuation, keeping only alphabetic tokens.
    import re
    return re.findall(r"[a-z']+", text.lower())


def _analyze_review(review: str) -> str:
    # Analyzes a product review using rule-based sentiment scoring.
    #
    # Algorithm overview:
    #   1. Tokenize the review into lowercase words (punctuation stripped).
    #   2. Walk each token; if a negation word is seen (e.g. "not", "never"),
    #      set a flag that flips the polarity of the very next sentiment word.
    #      "not great" → counts as negative instead of positive.
    #   3. Score = positive_hits - negative_hits, clamped to [-10, +10].
    #   4. Map the score to 1–5 stars using a linear scale.
    #   5. Match tokens against per-emotion keyword sets to detect feelings
    #      (joy, satisfaction, frustration, disappointment, anger).
    #      2+ keyword hits in one emotion → "strong"; 1 hit → "moderate".
    #   6. Return a formatted report with sentiment label, star rating,
    #      detected emotions, and the top positive/negative signal words.
    tokens = _tokenize(review)

    pos_hits: list[str] = []
    neg_hits: list[str] = []
    negate = False

    for token in tokens:
        if token in _NEGATIONS:
            negate = True
            continue

        is_pos = token in _POSITIVE_WORDS
        is_neg = token in _NEGATIVE_WORDS

        if negate:
            # Flip polarity: "not great" counts as negative
            if is_pos:
                neg_hits.append(f"not {token}")
            elif is_neg:
                pos_hits.append(f"not {token}")
            negate = False
        else:
            if is_pos:
                pos_hits.append(token)
            if is_neg:
                neg_hits.append(token)

    # Raw score: positive hits add 1, negative hits subtract 1, clamped to [-10, 10]
    raw = len(pos_hits) - len(neg_hits)
    clamped = max(-10, min(10, raw))

    # Map [-10, 10] → [1, 5] stars
    stars = round((clamped + 10) / 20 * 4 + 1)
    stars = max(1, min(5, stars))
    star_display = "★" * stars + "☆" * (5 - stars)

    # Overall sentiment label
    if clamped >= 4:
        sentiment = "Very Positive"
    elif clamped >= 1:
        sentiment = "Positive"
    elif clamped == 0:
        sentiment = "Neutral"
    elif clamped >= -3:
        sentiment = "Negative"
    else:
        sentiment = "Very Negative"

    # Detect which emotions are present and their intensity
    detected_emotions: list[str] = []
    token_set = set(tokens)
    for emotion, keywords in _EMOTIONS.items():
        hits = token_set & keywords
        if hits:
            intensity = "strong" if len(hits) >= 2 else "moderate"
            detected_emotions.append(f"  - {emotion.title()} ({intensity})")

    emotions_section = "\n".join(detected_emotions) if detected_emotions else "  - None detected"

    pos_summary = ", ".join(pos_hits[:6]) if pos_hits else "none"
    neg_summary = ", ".join(neg_hits[:6]) if neg_hits else "none"

    # Word count for context
    word_count = len(review.split())

    return (
        f"=== Product Review Analysis ===\n"
        f"Sentiment:         {sentiment}\n"
        f"Star Rating:       {star_display} ({stars}/5)\n"
        f"Score:             {clamped:+d} (positive hits: {len(pos_hits)}, negative hits: {len(neg_hits)})\n"
        f"Review Length:     {word_count} words\n"
        f"\nDetected Emotions:\n{emotions_section}\n"
        f"\nPositive Signals:  {pos_summary}\n"
        f"Negative Signals:  {neg_summary}"
    )


# Maps tool names (as the model calls them) to their Python implementations.
# The agent loop looks up the tool name here and passes the parsed args dict.
TOOL_FUNCTIONS = {
    "get_datetime":  lambda a: _get_datetime(),
    "calculate":     lambda a: _calculate(a["expression"]),
    "get_weather":   lambda a: _get_weather(a["city"]),
    "count_words":   lambda a: _count_words(a["text"]),
    "reverse_text":  lambda a: _reverse_text(a["text"]),
    "analyze_review": lambda a: _analyze_review(a["review"]),
}
