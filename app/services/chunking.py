
from app.services.embeddings import EmbeddingsService 
from app.config import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document



class ChunkingService:
    def __init__(self,tokenizer,max_tokens):
        self.tokenizer = tokenizer # for encode and decode for tokens inside the chunks text
        self.max_tokens = max_tokens    
        if settings.chunk_size > max_tokens - 10:
            raise ValueError(
                f"chunk_size ({settings.chunk_size}) must be <= {max_tokens - 10}"
            )
        self.recursive_text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )    
            
    def split_fixed_size(self,text)->list[str]:
        tokens= self.tokenizer.encode(text,add_special_tokens=False)
        chunks = []
        steps = settings.chunk_size - settings.chunk_overlap  
        for i in range(0,len(tokens),steps):  # 0 , 180 , 360 
            chunk=tokens[i:i + settings.chunk_size]
            chunks.append(self.tokenizer.decode(chunk))
        return chunks

    def split_recursive(self,text,source: str) -> list[Document]:
        doc = Document(page_content=text,metadata={"source":source})
        return self.recursive_text_splitter.split_documents([doc])
         
    def split(self,text,source:str)-> list[Document]:   
        if settings.chunking_strategy == "fixed":
            return [
                Document(page_content=chunk, metadata={"source": source}) 
                for chunk in self.split_fixed_size(text)]
        else:
            return self.split_recursive(text,source=source)
        

# if __name__ == "__main__":
#     from app.services.embeddings import EmbeddingsService

#     embeddings = EmbeddingsService()
#     chunker = ChunkingService(embeddings.get_tokenizer(), embeddings.get_max_tokens())

#     with open("article.txt", "r", encoding="utf-8") as f:
#         text = f.read()
#     chunks = chunker.split(text, "article.txt")
#     print(chunks[0].metadata)
#     print(chunks[0].page_content[:100])

    
