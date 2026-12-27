"""Count button presses to type test messages on the grid keyboard, with and without suggestions."""
import ctypes, os, subprocess, tempfile
MSGS = """what is the tallest building in the world?;can you explain how rainbows work?;tell me a story about a brave mouse;who invented the telephone?;draw me a castle on a hill;
i had a really bad day at work;what should i cook for dinner tonight?;how far away is the moon?;give me three names for a black cat;why do we dream?;that's funny, tell me another one;
is it safe to eat raw eggs?;help me write a birthday message for my mum;what year did world war two end?;how do i get better at chess?;make me a picture of a robot fishing;
recommend a good science fiction book;do penguins have knees?;thanks, that was helpful;what's the difference between a crocodile and an alligator?""".replace("\n", "").split(";")
KEYS = "qwertyuiopasdfghjkl'zxcvbnm,.?"
d = tempfile.mkdtemp(); so = d + "/w.dylib"
subprocess.check_call(["clang", "-O2", "-shared", "-o", so, "src/words.c", "src/words_data.c"])
L = ctypes.CDLL(so); Out = (ctypes.c_char * 24) * 2
def sug(t):
    o, n = Out(), ctypes.c_int()
    k = L.suggest(t.encode(), len(t), None, 0, o, ctypes.byref(n)); return [o[i].value.decode() for i in range(k)], n.value
def move(cur, ch):
    x, y = cur
    if ch == " ": tx, ty = (x if 2 <= x < 5 else 3 if x < 7 else 3), 3; cost = min((3 - y) % 4, (y - 3) % 4) + (0 if 2 <= x < 5 else 1 if x < 7 else 2)
    else: i = KEYS.index(ch); tx, ty = i % 10, i // 10; cost = min((tx - x) % 10, (x - tx) % 10) + min((ty - y) % 4, (y - ty) % 4)
    return (tx, ty), cost
def cost(m, nsug, extra):
    """extra[i] = presses to take suggestion i"""
    cur, t, n, picks = (0, 0), "", 0, 0
    while t != m:
        if nsug:
            s, k = sug(t); hit = None
            for i, w in enumerate(s[:nsug]):
                full = t[:len(t) - k] + w
                if m.startswith(full) and not m[len(full):len(full) + 1].isalpha() and m[len(full):len(full) + 1] != "'": hit = (i, full); break
            if hit:
                n += extra[hit[0]]; picks += 1; t = hit[1]
                if m[len(t):len(t) + 1] == " ": t += " "      # the space comes free
                continue
        c = m[len(t)]; cur, d_ = move(cur, c); n += d_ + 1; t += c
    return n, picks
if __name__ == "__main__":
    chars = sum(map(len, MSGS)); base = sum(cost(m, 0, ())[0] for m in MSGS)
    print(f"{len(MSGS)} messages, {chars} characters\ngrid only            {base/len(MSGS):6.1f} presses a message, {base/chars:.2f} a character")
    for name, k, e in (("on L and R", 2, (1, 1)),):
        n = sum(cost(m, k, e)[0] for m in MSGS); print(f"suggestions {name:18s}{n/len(MSGS):6.1f} presses a message, {n/chars:.2f} a character ({100-100*n/base:.0f}% fewer)")
    for m in MSGS[:4]: print("  ", m, cost(m, 0, ())[0], "->", cost(m, 2, (1, 1))[0])
    print(sug(""), sug("what "), sug("what is the "), sug("how do i "), sug("draw me a c"))
