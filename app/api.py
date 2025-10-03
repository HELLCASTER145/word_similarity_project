from fastapi import APIRouter, Query
from .model import WordSimilarityModel

router = APIRouter()

# Load trained model once
similarity_model = WordSimilarityModel("models/word2vec.model")

@router.get("/similar-words/")
async def get_similar_words(word: str = Query(..., min_length=1)):
    """
    API endpoint to fetch top 5 similar words for a given word.
    """
    response = similarity_model.get_similar_words(word, topn=5)
    return response
