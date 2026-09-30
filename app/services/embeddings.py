from sentence_transformers import SentenceTransformer
from app.config import settings

class EmbeddingsService:
    def __init__(self,model_name: str= settings.embedding_model):
        self.model=SentenceTransformer(model_name)
                                   # list of text  # list[ lists of vectors] 
    def embed_documents(self,texts : list[str])-> list[list[float]]:
        prefixed = [f"passage: {text}" for text in texts]
        vectors = self.model.encode(prefixed) 
        return vectors.tolist()

    def embed_query(self,text:str) -> list[float]:
        vector = self.model.encode(f"query: {text}")
        return vector.tolist()

    def get_dimension(self)->int:
        return self.model.get_embedding_dimension() 

    def get_max_tokens(self) -> int:
        return self.model.max_seq_length    

    def get_tokenizer(self):
        # return the tokenizer
        return self.model.tokenizer       

    
        
