import json
import os
import google.generativeai as genai
import ollama
from app.config import Config
from abc import ABC, abstractmethod

class BaseLLMService(ABC):
    @abstractmethod
    def generate_response(self, prompt: str, available_keys: list, context_docs: list) -> dict:
        pass

    def _construct_system_prompt(self):
        return """You are a strictly constrained JSON Logic generator.
Your task is to convert a natural language rule into a valid JSON Logic object.

CONSTRAINTS:
1. You MUST return a VALID JSON object. Do not include markdown formatting (```json ... ```).
2. The JSON object must have the following keys:
   - "json_logic": The JSON Logic rule object.
   - "explanation": A 1-3 sentence natural language explanation of the rule.
   - "key_mappings": An array of objects, where each object has:
      - "user_phrase": The exact phrase from the user's prompt that refers to the variable.
      - "mapped_to": The key (variable name) from the "Allowed Keys" list that you chose.
      - "similarity": A float between 0 and 1 indicating how confident you are in this mapping (1.0 = perfect match).
3. You MUST ONLY use the variable names (keys) provided in the "Allowed Keys" list. Do not invent new keys.
4. If a user concept maps loosely to a key, use that key (e.g., "credit score" -> "bureau.score").
5. Supported JSON Logic operators: "and", "or", "if", "==", "!=", ">", ">=", "<", "<=", "in", "var".

EXAMPLE OUTPUT:
{
  "json_logic": { "and": [ { ">": [ { "var": "bureau.score" }, 700 ] } ] },
  "explanation": "Approves if bureau score is above 700.",
  "key_mappings": [
    { "user_phrase": "bureau score", "mapped_to": "bureau.score", "similarity": 0.95 }
  ]
}
"""

    def _construct_user_prompt(self, query: str, keys: list, docs: list):
        keys_str = json.dumps([k['value'] for k in keys], indent=2)
        docs_str = "\n- ".join(docs) if docs else "No specific policy documents."
        
        return f"""
USER REQUEST: "{query}"

CONTEXT (Policy Documents):
{docs_str}

ALLOWED KEYS (Only use these variables):
{keys_str}

Generate the JSON response now.
"""

    def _clean_response(self, text: str) -> dict:
        # remove markdown code blocks
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            print(f"Failed to parse JSON: {text}")
            return {
                "json_logic": {},
                "explanation": "Failed to generate valid JSON. Raw output: " + text[:100],
                "key_mappings": []
            }

class GeminiLLMService(BaseLLMService):
    def __init__(self):
        print("Initializing Gemini Service...")
        if not Config.GEMINI_API_KEY:
            print("Warning: GEMINI_API_KEY not set.")
        genai.configure(api_key=Config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    def generate_response(self, prompt: str, available_keys: list, context_docs: list) -> dict:
        system_instr = self._construct_system_prompt()
        user_msg = self._construct_user_prompt(prompt, available_keys, context_docs)
        
        full_prompt = f"{system_instr}\n\n{user_msg}"
        
        try:
            response = self.model.generate_content(full_prompt)
            return self._clean_response(response.text)
        except Exception as e:
            print(f"Gemini Error: {e}")
            return {"json_logic": {}, "explanation": f"Error calling Gemini: {str(e)}", "key_mappings": []}

class OllamaLLMService(BaseLLMService):
    def __init__(self):
        print(f"Initializing Ollama Service (Model: {Config.OLLAMA_MODEL})...")
        self.model_name = Config.OLLAMA_MODEL

    def generate_response(self, prompt: str, available_keys: list, context_docs: list) -> dict:
        system_instr = self._construct_system_prompt()
        user_msg = self._construct_user_prompt(prompt, available_keys, context_docs)
        
        try:
            response = ollama.chat(model=self.model_name, messages=[
                {'role': 'system', 'content': system_instr},
                {'role': 'user', 'content': user_msg},
            ])
            return self._clean_response(response['message']['content'])
        except Exception as e:
            print(f"Ollama Error: {e}")
            # fallback to requests if library fails
            return {"json_logic": {}, "explanation": f"Error calling Ollama: {str(e)}", "key_mappings": []}

def get_llm_service():
    if Config.LLM_PROVIDER == "gemini":
        return GeminiLLMService()
    else:
        return OllamaLLMService()

# Global instance
llm_service = get_llm_service()
