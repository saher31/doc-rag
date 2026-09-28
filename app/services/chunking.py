
from app.services.embeddings import EmbeddingsService 
from app.config import settings


class ChunkingService:
    def __init__(self,tokenizer,max_tokens):
        self.tokenizer = tokenizer # for encode and decode for tokens instide the chuncks text
        self.max_tokens = max_tokens    
        if settings.chunk_size > max_tokens - 10:
            raise ValueError(
                f"chunk_size ({settings.chunk_size}) must be <= {max_tokens - 10}"
            )
            
    def split_fixed_size(self,text)->list[str]:
        tokens= self.tokenizer.encode(text,add_special_tokens=False)
        chunks = []
        steps = settings.chunk_size - settings.chunk_overlap  
        for i in range(0,len(tokens),steps):  # 0 , 180 , 360 
            chunk=tokens[i:i + settings.chunk_size]
            chunks.append(self.tokenizer.decode(chunk))
        return chunks

    def split_recursive(self,text)->list[str]: 
        chunks=[]
        paragraphs = text.split('\n\n')
        for p in paragraphs: 
            if not p.strip():  # Skip empty paragraphs if not False(p.strip()=>""=>False)
                continue 
            n_tokens = self.tokenizer.encode(p,add_special_tokens=False)
            if len(n_tokens) <= settings.chunk_size:
                chunks.append(p)
            else:
                sentensces = p.split(". ")
                current = ""
                for s in sentensces:
                    combined = current + s + ". "
                    n = self.tokenizer.encode(combined, add_special_tokens=False)
                    if len(n) <= settings.chunk_size:
                        current = combined
                    else :
                        if current: # important case where current is not empty , send it to the chunks
                            chunks.append(current)
                        s_tokens=self.tokenizer.encode(s,add_special_tokens=False)
                        if len(s_tokens) > settings.chunk_size:
                            chunks.extend(self.split_fixed_size(s)) # extract the iteration and add to chunks 
                            current = "" # make it empty
                        else:
                            current = s + ". " 
 
                if current:
                    chunks.append(current)  
        return chunks
         
    def split(self,text)-> list[str]:   
        if settings.chunking_strategy == "fixed":
            return self.split_fixed_size(text)  
        else:    
            return self.split_recursive(text)
        
            
        

