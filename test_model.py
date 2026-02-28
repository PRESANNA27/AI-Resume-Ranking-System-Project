from model import get_embedding
from sklearn.metrics.pairwise import cosine_similarity

text1 = "Python developer with machine learning and SQL experience"
text2 = "Looking for ML engineer skilled in Python and databases"

emb1 = get_embedding(text1)
emb2 = get_embedding(text2)

score = cosine_similarity(
    emb1.cpu().reshape(1, -1),
    emb2.cpu().reshape(1, -1)
)

print("Similarity Score:", score[0][0])