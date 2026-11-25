import io  # wrap uploaded bytes in a file-like object (BytesIO) so PdfReader can read them from memory
import os  # file path helpers, e.g. os.path.splitext to get the file extension
from langchain_core.documents import Document  # LangChain's text container: page_content + metadata (source, page)
from pypdf import PdfReader  # parse PDF files and extract the text of each page

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

class LoaderService:
    def load(self, filename: str, content: bytes) -> list[Document]:
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".txt":
            text = content.decode("utf-8") # convert from bytes -> str
            return [
               Document(
            page_content=text,
            metadata={"source": filename, "page": None}
                )]
        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(content))
            return [
                 Document(
                    page_content=text,
                    metadata={"source": filename, "page": i}
                 )
                for i, page in enumerate(reader.pages, start = 1)
                 if (text := page.extract_text()).strip()
            ]
            
        raise ValueError(f"Unsupported file type: {ext}")    