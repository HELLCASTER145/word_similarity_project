from gensim.models import Word2Vec
from .preprocessing import load_and_clean_data

def train_word2vec(parquet_path: str, save_path: str):
    sentences = load_and_clean_data(parquet_path)
    
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,  # embedding dimensions
        window=5,         # context window
        min_count=3,      # ignore rare words
        workers=4,
        sg=1              # skip-gram
    )
    
    model.save(save_path)
    print(f" Model trained and saved at {save_path}")



if __name__ == "__main__":
    parquet_path = "data/stack_overflow_tech_final.parquet"
    save_path = "models/word2vec.model"
    train_word2vec(parquet_path, save_path)
