from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class RuleRequest(BaseModel):
    prompt: str
    context_docs: Optional[List[str]] = None

class KeyMapping(BaseModel):
    user_phrase: str
    mapped_to: str
    similarity: float

class RuleResponse(BaseModel):
    json_logic: Dict[str, Any]
    explanation: str
    used_keys: List[str]
    key_mappings: List[KeyMapping]
    confidence_score: float = 0.0
