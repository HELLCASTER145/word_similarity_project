from gensim.models import Word2Vec

class WordSimilarityModel:
    def __init__(self, model_path: str):
        self.model = Word2Vec.load(model_path)
    
    def get_similar_words(self, word: str, topn: int = 5):
        """
        Returns top-N most similar words for a given input word.
        Handles errors gracefully if word not in vocab.
        """
        if not word or not isinstance(word, str):
            return {"error": "Invalid input word."}
        
        word = word.lower()
        if word not in self.model.wv:
            return {"error": f"'{word}' not found in vocabulary."}
        
        results = self.model.wv.most_similar(word, topn=topn)
        return {"word": word, "similar_words": results}
