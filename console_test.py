import random
from sentence_transformers import SentenceTransformer, util
import torch
import bisect

def load_words(file_path="russian-mnemonic-words.txt"):
    with open(file_path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def rank_words(target, words, model, batch_size=64):
    print(f"Вычисляем ранжирование по слову: {target} ...")
    target_emb = model.encode(target, convert_to_tensor=True)

    word_embs = []
    total = len(words)

    for start_idx in range(0, total, batch_size):
        end_idx = min(start_idx + batch_size, total)
        batch_words = words[start_idx:end_idx]
        batch_embs = model.encode(batch_words, convert_to_tensor=True)
        word_embs.append(batch_embs)
        print(f"\rРанжирование: {end_idx} / {total}", end='', flush=True)

    print()
    word_embs = torch.cat(word_embs)
    similarities = util.cos_sim(target_emb, word_embs)[0]

    word_scores = {w: s for w, s in zip(words, similarities.tolist())}

    sorted_scores = sorted(word_scores.values(), reverse=True)

    return word_scores, sorted_scores, target_emb, model

def find_position(word, word_scores, sorted_scores, target_emb, model):
    word_lc = word.strip().lower()
    if word_lc in word_scores:
        score = word_scores[word_lc]
    else:
        word_emb = model.encode(word_lc, convert_to_tensor=True)
        score = util.cos_sim(target_emb, word_emb).item()

    inverted_scores = [-s for s in sorted_scores]
    pos = bisect.bisect_left(inverted_scores, -score) + 1
    return pos, score

def main():
    print("Загрузка модели...")
    model = SentenceTransformer("cointegrated/rubert-tiny2")
    print("Загрузка слов...")
    words = load_words()
    words = [w.lower() for w in words]

    target = random.choice(words)
    print(f"Загадано слово: {target}")

    word_scores, sorted_scores, target_emb, model = rank_words(target, words, model)

    used_words = dict()  # слово -> similarity

    print("Игра началась! Введи слово, чтобы узнать его позицию по близости.")
    print("Для выхода введи 'exit'.")

    while True:
        user_input = input(">>> ").strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("Выход из игры.")
            break

        word_lc = user_input.lower()

        if word_lc in used_words:
            print(f"Слово '{user_input}' уже было введено ранее.")
            # Показываем топ 5 из введенных
        else:
            pos, score = find_position(user_input, word_scores, sorted_scores, target_emb, model)
            used_words[word_lc] = score

            if word_lc == target:
                print(f"Поздравляю! Ты угадал слово '{target}'!")
                break

            print(f"Слово '{user_input}' занимает позицию {pos} по близости к загаданному (сходство: {score:.4f}).")

        # Показываем топ 5 введённых слов по близости
        if used_words:
            print("Топ-5 введённых слов по близости:")
            top5 = sorted(used_words.items(), key=lambda x: x[1], reverse=True)[:5]
            for w, sc in top5:
                print(f"  {w} — сходство {sc:.4f}")

if __name__ == "__main__":
    main()
