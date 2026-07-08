from app.embeddings.embedder import Embedder
from app.vectorstore.database import VectorDatabase

db = VectorDatabase()
db.open_table()

embedder = Embedder()

query = "What is Artificial Intelligence?"

embedding = embedder.embed_text(query)

results = (
    db.table.search(embedding)
    .limit(3)
    .to_list()
)

print(f"Results returned: {len(results)}")

for r in results:
    print(
        r["source"],
        r["_distance"]
    )