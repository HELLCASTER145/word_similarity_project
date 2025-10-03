from fastapi import FastAPI
from .api import router

app = FastAPI(
    title="Word Similarity API",
    description="Find similar words using Word2Vec"
)

# Include API routes
app.include_router(router)
