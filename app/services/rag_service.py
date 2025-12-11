import numpy as np
from app.services.embedding_service import embedding_service

POLICY_DOCS = [
    "Credit Score Policy: Minimum bureau score required is 650. For high risk applicants (NTC), 700 is preferred.",
    "Vintage Policy: Business must be operational for at least 2 years. 3 years is ideal for larger loans.",
    "Income Policy: Primary applicant monthly income should exceed 25,000 INR.",
    "Negative Profile: Applicants with 'fraud' tag, suit filed, or wilful default are automatically rejected.",
    "Debt Ratio: FOIR (Fixed Obligation to Income Ratio) should not exceed 60%.",
    "Banking: Average monthly turnover in the bank account should be healthy, ideally > 50,000.",
    "GST Policy: GST registration should be at least 12 months old. Missed returns are a negative signal.",
]

class RagService:
    def __init__(self):
        print("Initializing RAG Service...")
        self.docs = POLICY_DOCS
        # embed docs using shared model
        self.doc_embeddings = embedding_service.model.encode(self.docs)
        print("Policy docs indexed.")

    def retrieve_context(self, user_query: str, top_k: int = 2) -> list[str]:
        """
        retrieves most relevant policy docs
        """
        query_embedding = embedding_service.model.encode([user_query])[0]
        
        # calculate cosine similarity
        norm_query = np.linalg.norm(query_embedding)
        norm_docs = np.linalg.norm(self.doc_embeddings, axis=1)
        
        dot_products = np.dot(self.doc_embeddings, query_embedding)
        
        valid_norms = (norm_docs * norm_query)
        # avoid division by zero
        cosine_similarities = np.divide(dot_products, valid_norms, out=np.zeros_like(dot_products), where=valid_norms!=0)
        
        # get top k indices
        top_indices = np.argsort(cosine_similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            # threshold for relevance
            if cosine_similarities[idx] > 0.2:
                results.append(self.docs[idx])
                
        return results

rag_service = RagService()

