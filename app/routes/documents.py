from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from app.services import RAGService
from app.dependencies import get_rag
from app.schemas.documents import IngestResponse

document_router = APIRouter(prefix="/documents", tags=["documents"])

@document_router.post("/",response_model=IngestResponse)
async def upload_document(file: UploadFile = File(), rag: RAGService = Depends(get_rag)):
    if not file.filename.endswith('.txt'):
        raise HTTPException(
            status_code=400,
            detail="Only text files are allowed"
        )
    content_bytes = await file.read()
    try:
        text = content_bytes.decode("utf-8")
    except:
        raise HTTPException(
            status_code=400,
            detail="Invalid text encoding"
        )
    chunks_count = await rag.ingest(text=text, source=file.filename)
    return IngestResponse( source=file.filename, chunks=chunks_count)