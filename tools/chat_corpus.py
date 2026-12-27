"""Write data/chat-corpus.txt: typical short messages people type to a chatbot. Only gen_words.py reads it.
Needs OPENROUTER_API_KEY. The file is kept, so this only has to run once."""
import json, os, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
TOPICS = """greetings and small talk;asking what the bot is;jokes and riddles;history questions;geography and capitals;space and planets;animals;physics basics;
chemistry basics;biology and the body;math and arithmetic;cooking and recipes;food and drink;travel advice;weather and seasons;music and bands;movies;tv shows;books and authors;
video games;the game boy and nintendo;retro computers;programming help;how the internet works;ai and language models;sports;fitness and sleep;health worries;feelings and mood;
friends and dating;family;work and email;school homework;exam study;writing poems;writing short stories;role playing a character;asking to draw a picture;asking for images of animals;
asking for images of places;follow-ups like tell me more or explain that;follow-ups that correct the bot;asking to shorten or rewrite;asking for lists of ideas;gift ideas;party planning;
word meanings and spelling;translation;languages;money and budgeting;shopping advice;cars and bikes;home repair;gardening;pets;philosophy;opinions and debates;trivia quizzes;news and politics basics;
law and rules basics;maps and directions;dates and times;famous people;inventions;art and design;photography;crafts and hobbies;board games and chess;card games;kids asking questions;bedtime stories;thanks and goodbyes""".replace("\n", "").split(";")


def ask(t):
    body = {"model": "anthropic/claude-haiku-5.5", "max_tokens": 3000, "messages": [{"role": "user", "content":
            f"Write 70 different short messages a person might type to a chat assistant on a tiny handheld keyboard. Topic: {t}. "
            "3 to 14 words each, everyday wording, varied openings, a mix of questions, requests and replies. One per line, no numbering, no quotes."}]}
    r = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                               {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json", "User-Agent": "token-boy"})
    for i in range(3):
        try:
            d = json.loads(urllib.request.urlopen(r, timeout=90).read()); return d["choices"][0]["message"]["content"], d.get("usage", {})
        except Exception as e: err = e
    print("failed:", t, err); return "", {}


with ThreadPoolExecutor(12) as ex: res = list(ex.map(ask, TOPICS))
lines = {re.sub(r"^[\d.\-* ]+", "", l).strip() for t, _ in res for l in t.splitlines()}
lines = sorted(l for l in lines if 2 <= len(l.split()) <= 18 and l.isascii())
open("data/chat-corpus.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "messages from", len(TOPICS), "topics; cost $%.3f" % sum(u.get("cost", 0) or 0 for _, u in res))
