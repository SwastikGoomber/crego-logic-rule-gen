import numpy as np
from sentence_transformers import SentenceTransformer
from app.utils.consts import SAMPLE_STORE_KEYS
from app.config import Config

class EmbeddingService:
    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL_NAME)
        self.keys = SAMPLE_STORE_KEYS
        
        # combine label and value for context
        self.key_texts = [f"{k['label']} ({k['group']})" for k in self.keys]
        self.key_embeddings = self.model.encode(self.key_texts)
        print("Embedding model loaded and keys indexed.")

    def find_closest_keys(self, user_query: str, threshold: float = 0.3, top_k: int = 5):

        query_embedding = self.model.encode([user_query])[0]
        
        # calculate cosine similarity
        norm_query = np.linalg.norm(query_embedding)
        norm_keys = np.linalg.norm(self.key_embeddings, axis=1)
        
        dot_products = np.dot(self.key_embeddings, query_embedding)
        cosine_similarities = dot_products / (norm_keys * norm_query)
        
        top_indices = np.argsort(cosine_similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            score = float(cosine_similarities[idx])
            if score >= threshold:
                key_data = self.keys[idx].copy()
                key_data['similarity'] = score
                results.append(key_data)
                
        return results

    def find_suggestions_for_unknown(self, phrase: str, top_k: int = 3):
        """
        search specific phrase with low threshold for suggestions
        """
        return self.find_closest_keys(phrase, threshold=0.0, top_k=top_k)

# Singleton instance
embedding_service = EmbeddingService()
