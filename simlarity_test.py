from sentence_transformers import SentenceTransformer, util

# Загружаем модель (при первом запуске скачается ~130MB)
model = SentenceTransformer("cointegrated/rubert-tiny2")

# Пример сравнения двух слов
word1 = "король"
word2 = "корона"

# Вычисляем эмбеддинги
emb1 = model.encode(word1, convert_to_tensor=True)
emb2 = model.encode(word2, convert_to_tensor=True)

# Косинусное сходство
similarity = util.cos_sim(emb1, emb2)
print(f"Сходство между '{word1}' и '{word2}': {similarity.item():.4f}")
