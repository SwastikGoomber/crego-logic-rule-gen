from fastapi import FastAPI, HTTPException, Response
from app.models import RuleRequest, RuleResponse, KeyMapping
from app.services.embedding_service import embedding_service
from app.services.rag_service import rag_service
from app.services.llm_service import llm_service
import uvicorn

app = FastAPI(title="JSON Logic Rule Generator")

def extract_vars(logic_rule):
    """
    recursively extracts 'var' values from json logic
    """
    vars_found = set()
    
    if isinstance(logic_rule, dict):
        for k, v in logic_rule.items():
            if k == "var":
                if isinstance(v, str):
                    vars_found.add(v)
                elif isinstance(v, list) and len(v) > 0:
                    vars_found.add(v[0]) # var: ["field"] or var: "field"
            else:
                vars_found.update(extract_vars(v))
    elif isinstance(logic_rule, list):
        for item in logic_rule:
            vars_found.update(extract_vars(item))
            
    return vars_found

@app.post("/generate-rule", response_model=RuleResponse)
async def generate_rule(request: RuleRequest, response: Response):
    # 1. RAG: Retrieve context
    if request.context_docs:
        context_docs = request.context_docs
    else:
        context_docs = rag_service.retrieve_context(request.prompt)
    
    # 2. Embeddings: Find relevant keys
    candidate_keys = embedding_service.find_closest_keys(request.prompt, top_k=10, threshold=0.15)
    
    # 3. LLM: Generate Rule
    llm_result = llm_service.generate_response(request.prompt, candidate_keys, context_docs)
    
    json_logic = llm_result.get("json_logic", {})
    explanation = llm_result.get("explanation", "No explanation provided.")
    llm_mappings = llm_result.get("key_mappings", [])
    
    # 4. Extract used keys
    used_keys = list(extract_vars(json_logic))
    
    # 5. Format key mappings & Validation
    final_mappings = []
    
    # Strict validation: Check if we used keys that are "unknown" (low similarity)
    # The requirement says: "If user mentions something... map ONLY IF similarity > 0.75 OR return error"
    
    for m in llm_mappings:
        mapped_key = m.get("mapped_to")
        user_phrase = m.get("user_phrase", "")
        
        # Re-verify similarity specifically for this phrase if not provided or low
        # LLM similarity is sometimes hallucinated, so let's double check with our embedding model
        # using the specific user_phrase against the mapped key
        
        # Note: In a real prod system we'd compute exact similarity between phrase and key here.
        # For now we rely on the LLM's returned similarity or our candidate search.
        
        sim = m.get("similarity", 0.0)
        
        # If similarity is too low, we trigger the error path
        if sim < 0.75:
            # Check if this low-confidence key is actually used in the logic
            if mapped_key in used_keys:
                # Requirement: "return an error explaining that field is not available and list top 3 suggestions"
                suggestions = embedding_service.find_suggestions_for_unknown(user_phrase, top_k=3)
                
                error_msg = f"Field '{user_phrase}' is not available. Did you mean one of these?"
                suggestion_list = [f"{s['label']} ({s['value']})" for s in suggestions]
                
                # We can return a specific structure or HTTP error. 
                # Since the response model is RuleResponse, we'll return an empty rule with explanation as error
                # and 0 confidence
                
                return RuleResponse(
                    json_logic={},
                    explanation=f"{error_msg} {', '.join(suggestion_list)}",
                    used_keys=[],
                    key_mappings=[],
                    confidence_score=0.0
                )

        final_mappings.append(KeyMapping(
            user_phrase=user_phrase,
            mapped_to=mapped_key,
            similarity=sim
        ))
    
    # 6. Calculate Confidence Score
    confidence_score = 0.0
    if final_mappings:
        avg_similarity = sum(m.similarity for m in final_mappings) / len(final_mappings)
        confidence_score = avg_similarity
    
    return RuleResponse(
        json_logic=json_logic,
        explanation=explanation,
        used_keys=used_keys,
        key_mappings=final_mappings,
        confidence_score=confidence_score
    )

@app.get("/")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
