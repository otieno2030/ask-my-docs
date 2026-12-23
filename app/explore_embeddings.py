"""See embeddings in action:  python -m app.explore_embeddings"""
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

question = "time off after having a baby"
candidates = [
    "Maternity leave is 3 months on full pay.",
    "The company provides a one-off home office allowance of KSh 15,000.",
    "Alcohol is never reimbursable.",
]

# Turn the texts into vectors (lists of 384 numbers).
q_vec = model.encode(question, normalize_embeddings=True)
c_vecs = model.encode(candidates, normalize_embeddings=True)

print(f"A vector has {len(q_vec)} numbers. The first 5: {q_vec[:5].round(3)}\n")
print(f"Question: {question}\n")

# With normalized vectors, a dot product (@) IS the cosine similarity.
for text, vec in zip(candidates, c_vecs):
    print(f"similarity = {q_vec @ vec:.2f}   {text}")