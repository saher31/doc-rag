from pydantic import BaseModel, Field

# make sure from ingest 
class IngestResponse(BaseModel):
    source: str
    chunks: int 
    