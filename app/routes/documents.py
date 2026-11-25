import os
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from app.services import RAGService
from app.dependencies import get_rag
from app.schemas.documents import IngestResponse
from app.services.loaders import SUPPORTED_EXTENSIONS
from pypdf.errors import PdfReadError

document_router = APIRouter(prefix="/documents", tags=["documents"])

@document_router.post("/",response_model=IngestResponse)
async def upload_document(file: UploadFile = File(), rag: RAGService = Depends(get_rag)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Only {', '.join(SUPPORTED_EXTENSIONS)} files are supported")

    content = await file.read()
    try:
        chunks = await rag.ingest(file.filename, content)
    except (UnicodeDecodeError, PdfReadError, ValueError):
        raise HTTPException(status_code=400, detail="Could not read the file")
    
    return IngestResponse(source=file.filename, chunks=chunks)