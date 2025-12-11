# JSON Logic Rule Generator with RAG & Embeddings

A FastAPI-based application that converts natural language prompts into valid JSON Logic rules using local embeddings (SentenceTransformers) and an LLM (Gemini or Ollama).

## Features

- **Natural Language to JSON Logic**: Converts complex rules into machine-readable JSON Logic.
- **Strict Key Mapping**: Maps user concepts to a predefined set of ~40 store keys using semantic similarity (`all-MiniLM-L6-v2`).
- **RAG Context**: Retrieves relevant policy snippets to guide the LLM.
- **Dual LLM Support**: Toggle between Google Gemini API and local Ollama models.
- **Explanations**: Provides natural language explanations for generated rules.
- **Interactive CLI**: Test your own prompts via terminal.

## Prerequisites

- Python 3.9+
- **Gemini API Key** (optional, for Gemini mode)
- **Ollama** (optional, for local mode) with `gemma3:1b` (or similar) pulled.

## Installation

1. Clone the repo.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up `.env` file (optional, defaults provided in `app/config.py`):
   ```
   LLM_PROVIDER=ollama  # or gemini
   GEMINI_API_KEY=your_key_here
   OLLAMA_MODEL=gemma3:1b
   ```

## Running the Application

Start the server:
```bash
uvicorn app.main:app --reload
```
Or directly via python:
```bash
python -m app.main
```

Server runs at `http://localhost:8000`.

## Usage

### Endpoint: `POST /generate-rule`

**Request:**
```json
{
  "prompt": "Approve if bureau score > 700 and business vintage at least 3 years."
}
```

**Response:**
```json
{
  "json_logic": {
    "and": [
      { ">": [ { "var": "bureau.score" }, 700 ] },
      { ">=": [ { "var": "business.vintage_in_years" }, 3 ] }
    ]
  },
  "explanation": "Approves if bureau score is greater than 700 and vintage is at least 3 years.",
  "used_keys": ["bureau.score", "business.vintage_in_years"],
  "key_mappings": [
    {
      "user_phrase": "bureau score",
      "mapped_to": "bureau.score",
      "similarity": 1.0
    },
    {
      "user_phrase": "vintage",
      "mapped_to": "business.vintage_in_years",
      "similarity": 0.92
    }
  ],
  "confidence_score": 0.96
}
```

## Running Tests

### Automated Tests
Runs a set of predefined example prompts (including edge cases). Ensure the server is running, then run:

```bash
python tests/test_manual.py
```

### Interactive Mode
Test the API with your own custom prompts in a CLI:

```bash
python interactive.py
```
