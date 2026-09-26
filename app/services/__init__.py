"""
Services Package Initialization
Re-exports core services to support both import styles:
1. Clean / Simplified Import (Recommended):
    from app.services import EmbeddingsService
2. Direct / Explicit Import:
    from app.services.embeddings import EmbeddingsService
"""

from .embeddings import EmbeddingsService 

# this will allow us to do -> from app.services import * 
__all__= ["EmbeddingsService"] 
 