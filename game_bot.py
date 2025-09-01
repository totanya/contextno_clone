import logging
import random
from sentence_transformers import SentenceTransformer, util
import torch
import bisect
from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    filters, ContextTypes
)

# Загрузка списка слов

def load_words(path="russian_nouns.txt"):
    with open(path, encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]

# Ранжирование слов по близости

def rank_words(target, words, model, batch_size=64):
    target_emb = model.encode(target, convert_to_tensor=True)
    word_embs = []
    for i in range(0, len(words), batch_size):
        batch = words[i:i+batch_size]
        embs = model.encode(batch, convert_to_tensor=True)
        word_embs.append(embs)
    word_embs = torch.cat(word_embs)
    sims = util.cos_sim(target_emb, word_embs)[0]
    word_scores = {w: s for w, s in zip(words, sims.tolist())}
    sorted_scores = sorted(word_scores.values(), reverse=True)
    return word_scores, sorted_scores, target_emb

# Получение позиции и сходства

def get_position(word, word_scores, sorted_scores, target_emb, model):
    word = word.lower().strip()
    if word in word_scores:
        score = word_scores[word]
    else:
        word_emb = model.encode(word, convert_to_tensor=True)
        score = util.cos_sim(target_emb, word_emb).item()
    pos = bisect.bisect_left([-s for s in sorted_scores], -score) + 1
    return pos, score

# Команда /start

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    words = context.bot_data["words"]
    model = context.bot_data["model"]

    target = random.choice(words)
    chat_title = update.effective_chat.title or update.effective_chat.username or str(update.effective_chat.id)
    print(f"[GAME START] Chat: {chat_title} | Target word: {target}")
    await update.message.reply_text(f"Игра начинается! Подожди, пока я загружу слова...")
    word_scores, sorted_scores, target_emb = rank_words(target, words, model)

    context.chat_data["target"] = target
    context.chat_data["word_scores"] = word_scores
    context.chat_data["sorted_scores"] = sorted_scores
    context.chat_data["target_emb"] = target_emb
    context.chat_data["used_words"] = {}

    await update.message.reply_text("Новая игра началась! Введи одно слово, чтобы попытаться угадать.")

# Команда /hint

async def hint(update: Update, context: ContextTypes.DEFAULT_TYPE):
    used = context.chat_data.get("used_words", {})
    if not used:
        await update.message.reply_text("Ты ещё не вводил ни одного слова.")
        return
    # Найти лучшее использованное слово (максимальный score)
    best_word, (best_score, best_pos) = max(used.items(), key=lambda x: x[1][0])
    # Получить список всех слов, отсортированных по близости к цели
    sorted_words = sorted(context.chat_data["word_scores"].items(), key=lambda x: x[1], reverse=True)
    # Найти позицию лучшего использованного слова в этом списке
    best_idx = next((i for i, (w, _) in enumerate(sorted_words) if w == best_word), None)
    total = len(sorted_words)
    hint_positions = []
    if best_idx >= 1000:
        hint_positions = [1000, 750, 500, 350]
        # Add 10% steps from 0.3*best_idx to best_idx
        step = int(0.1 * best_idx)
        if step < 1:
            step = 1
        for pos in range(int(0.3*best_idx), best_idx, step):
            if pos not in hint_positions and pos > 0:
                hint_positions.append(pos)
        hint_positions = sorted(set(hint_positions))
        # Find first available unused word at each position
        for pos in hint_positions:
            if pos < total:
                w, s = sorted_words[pos]
                if w not in used:
                    # Add hinted word to used_words
                    context.chat_data["used_words"][w] = (s, pos+1)
                    await update.message.reply_text(f"Подсказка: слово на позиции {pos+1} — {w} (сходство: {s:.4f})")
                    # Print used words
                    top5 = sorted(context.chat_data["used_words"].items(), key=lambda x: x[1][0], reverse=True)[:5]
                    lines = [f"{ww} — {pp}" for ww, (ss, pp) in top5]
                    await update.message.reply_text("Топ-5 слов по близости:\n" + "\n".join(lines))
                    return
        await update.message.reply_text("Нет подходящих слов для подсказки.")
        return
    else:
        # Ищем ближайшие неиспользованные слова вокруг best_idx (например, 2-5 позиций ниже best_idx)
        hint_range = 5
        candidates = []
        for offset in range(1, hint_range+1):
            idx = best_idx + offset
            if idx < len(sorted_words):
                w, s = sorted_words[idx]
                if w not in used:
                    candidates.append((w, s, idx+1))
        if not candidates:
            await update.message.reply_text("Нет подходящих слов для подсказки.")
            return
        word, score, pos = random.choice(candidates)
        # Add hinted word to used_words
        context.chat_data["used_words"][word] = (score, pos)
        await update.message.reply_text(f"Подсказка: близкое слово — {word} (позиция: {pos}, сходство: {score:.4f})")
        # Print used words
        top5 = sorted(context.chat_data["used_words"].items(), key=lambda x: x[1][0], reverse=True)[:5]
        lines = [f"{ww} — {pp}" for ww, (ss, pp) in top5]
        await update.message.reply_text("Топ-5 слов по близости:\n" + "\n".join(lines))

# Обработка текста

async def handle_word(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip().lower()

    if len(text.split()) != 1:
        return

    if "target" not in context.chat_data:
        await update.message.reply_text("Сначала начни игру с /start.")
        return

    if text in context.chat_data["used_words"]:
        await update.message.reply_text("Это слово ты уже вводил.")
    elif text not in context.chat_data["word_scores"]:
        await update.message.reply_text("Такого слова нет в словаре.")
        return
    else:
        pos, score = get_position(
            text,
            context.chat_data["word_scores"],
            context.chat_data["sorted_scores"],
            context.chat_data["target_emb"],
            context.bot_data["model"]
        )
        context.chat_data["used_words"][text] = (score, pos)

        if text == context.chat_data["target"]:
            user_name = update.effective_user.full_name or update.effective_user.username or str(update.effective_user.id)
            chat_title = update.effective_chat.title or update.effective_chat.username or str(update.effective_chat.id)
            print(f"[WINNER] Chat: {chat_title} | Winner: {user_name} | Word: {text}")
            await update.message.reply_text(f"Поздравляю, {user_name}! Ты угадал слово: {text.upper()} 🎉")
            # Start a new game automatically
            await start(update, context)
            return
        else:
            await update.message.reply_text(f"Слово '{text}' занимает позицию {pos} (сходство: {score:.4f})")

    top5 = sorted(context.chat_data["used_words"].items(), key=lambda x: x[1][0], reverse=True)[:5]
    lines = [f"{w} — {p}" for w, (s, p) in top5]
    await update.message.reply_text("Топ-5 слов по близости:\n" + "\n".join(lines))

# Основной запуск

def main():

    TOKEN = "7837516800:AAH77UkZiG3H5MbY-85kFwurMjez-pL_qkc"

    model = SentenceTransformer("cointegrated/rubert-tiny2")
    words = load_words()

    app = Application.builder().token(TOKEN).build()
    app.bot_data["words"] = words
    app.bot_data["model"] = model

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("hint", hint))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_word))

    print("Бот запущен...")
    app.run_polling()

if __name__ == "__main__":
    main()