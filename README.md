# vibecoding-cohort1

A Flask-based AI agent application with a streaming chat interface, conversation assistant, and a tool-calling coding agent.

## Setup

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Add your OpenAI API key to a .env file
echo "OPENAI_API_KEY=sk-..." > .env

# Run the app
flask --app app run --debug
```

The app runs at `http://localhost:5000`.

## Pages

| URL | Description |
|-----|-------------|
| `/` | Single-shot LLM chat — one prompt, one response |
| `/asistan` | Conversational assistant with session history |
| `/agent` | Tool-calling agent with step-by-step UI |

## Agent Tools

The coding agent (`/agent`) has access to the following tools, defined in `backend/tools/__init__.py`:

### New Tools

| Tool | Description | Example prompt |
|------|-------------|----------------|
| `get_datetime` | Returns the current date and time | "What time is it?" |
| `calculate` | Evaluates a math expression (`+`, `-`, `*`, `/`, `sqrt`, `pi`) | "What is 15 * 7 + sqrt(144)?" |
| `get_weather` | Returns simulated weather for any city (random values) | "What's the weather in Tokyo?" |
| `count_words` | Counts the number of words in a given text | "How many words are in this sentence?" |
| `reverse_text` | Reverses a string character by character | "Reverse the word 'hello'" |
| `analyze_review` | Analyzes a product review and returns a structured sentiment evaluation | "Analyze this review: I love this product but delivery was slow." |

#### `analyze_review` — How it works

Accepts any product review text and returns:

- **Sentiment label** — Very Positive / Positive / Neutral / Negative / Very Negative
- **Star rating** — 1–5 stars derived from the sentiment score
- **Score** — raw count of positive hits minus negative hits, with negation awareness (`"not great"` counts as negative)
- **Detected emotions** — Joy, Satisfaction, Frustration, Disappointment, Anger (with intensity: strong / moderate)
- **Key signals** — up to 6 positive and 6 negative keywords found in the text

Example output:
```
=== Product Review Analysis ===
Sentiment:         Positive
Star Rating:       ★★★★☆ (4/5)
Score:             +3 (positive hits: 5, negative hits: 2)
Review Length:     33 words

Detected Emotions:
  - Joy (strong)
  - Satisfaction (moderate)
  - Frustration (moderate)

Positive Signals:  love, amazing, fast, quality
Negative Signals:  damaged, not helpful
```

Implemented in pure Python — no external APIs or ML libraries. Uses a keyword whitelist with negation flipping (`not`, `never`, `didn't`, etc.) to handle phrases like `"not helpful"` correctly.

### Built-in Tools

| Tool | Description |
|------|-------------|
| `terminal` | Runs a shell command in `/tmp/agent_workspace` |
| `dosya_oku` | Reads a file from disk |
| `dosya_yaz` | Writes content to a file |

## How the Agent Works

Each time you send a prompt, the agent enters a loop:

1. **Step N** — calls the OpenAI API with your prompt and the full tool list
2. If the model requests a tool, the agent runs it and feeds the result back into the conversation
3. The loop repeats until the model returns a plain text answer with no tool calls

Each iteration of the loop is displayed as a numbered step in the UI, showing the tool called, its arguments, and its result.

## Project Structure

```
app.py                  # Flask routes and session management
agent.py                # Agent class with tool-calling loop
asistan.py              # Assistant class with conversation history
llm.py                  # OpenAI client and single-shot streaming
backend/
  tools/
    __init__.py         # TOOL_DEFINITIONS and TOOL_FUNCTIONS for new tools
frontend/
  index.html            # LLM chat UI
  asistan.html          # Assistant chat UI
  agent.html            # Agent step-by-step UI
```

## Contributing

Open a pull request with your changes.
