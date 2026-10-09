from sentence_transformers import SentenceTransformer
from app.config import settings
from  langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

# we give to to QdrantVectorStore so take it must be from type embeddings
class EmbeddingsService(Embeddings):
    def __init__(self,model_name: str= settings.embedding_model):
        self.lc_embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
        )
                                   # list of text  # list[ lists of vectors] 
    def embed_documents(self,texts : list[str])-> list[list[float]]:
        prefixed = [f"passage: {text}" for text in texts]
        return self.lc_embeddings.embed_documents(prefixed)
       

    def embed_query(self,text:str) -> list[float]:
        return self.lc_embeddings.embed_query(f"query: {text}")

    #  _client is the underlying SentenceTransformer (internal attribute, may change in future versions)
    def get_dimension(self)->int:
        return self.lc_embeddings._client.get_sentence_embedding_dimension() 

    def get_max_tokens(self) -> int:
        return self.lc_embeddings._client.max_seq_length    

    def get_tokenizer(self):
        # return the tokenizer
        return self.lc_embeddings._client.tokenizer       

    
        
