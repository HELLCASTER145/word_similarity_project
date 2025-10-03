This project trains a Word2Vec model on Stack Overflow technical Q&A data and exposes a FastAPI API to query the most similar words for a given input. It demonstrates text preprocessing, word embeddings, and API deployment in Python.



word_similarity_project/
│── app/
│   ├── main.py              # FastAPI app
│   ├── api.py               # API route logic
│   ├── model.py             # Model loading & querying
│   ├── preprocessing.py     # Data cleaning functions
│   ├── training.py          # Train & save word embeddings
│── data/
│   └── stack_overflow_tech_final.parquet  # Raw dataset
│── models/
│   └── word2vec.model       # Trained embeddings
│── requirements.txt
│── README.md

To clone:
git clone https://github.com/HELLCASTER145/word_similarity_project.git
cd word_similarity_project


To Create a virtual environment:
python -m venv project1





Running the API

Start the FastAPI server:

uvicorn app.main:app --reload


The API will run at: http://127.0.0.1:8000

Swagger UI is available at: http://127.0.0.1:8000/docs

API Usage

Endpoint: /similar-words/
Method: GET
Query Parameter: word (the input word)

Example Request:
curl "http://127.0.0.1:8000/similar-words/?word=python"

Example Response:
{
  "word": "python",
  "similar_words": [
    ["django", 0.82],
    ["flask", 0.79],
    ["java", 0.72],
    ["ruby", 0.70],
    ["csharp", 0.68]
  ]
}


If the word is not found in the vocabulary, the API returns an error message.

Notes

The virtual environment (project1/), data, and models folders are excluded from GitHub via .gitignore.

Train the model locally before using the API.

The API uses the trained Word2Vec model to fetch similar words efficiently.

Dependencies

Listed in requirements.txt:

fastapi
uvicorn
pandas
gensim
pyarrow


