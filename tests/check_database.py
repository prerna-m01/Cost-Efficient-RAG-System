from app.embeddings.embedder import Embedder
from app.vectorstore.database import VectorDatabase

db = VectorDatabase()
db.open_table()

print("Rows:", db.table.count_rows())

embedder = Embedder()

query = "What is Artificial Intelligence?"

embedding = embedder.embed_text(query)

print("Embedding length:", len(embedding))

results = db.search(
    embedding=embedding,
    k=3,
)

print("\nResults returned:", len(results))

for r in results:
    print(
        r["source"],
        r["_distance"]
    )