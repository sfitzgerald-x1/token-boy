"""Original music for the demo video, limited to what a Game Boy Advance could play: two pulse channels, a 4-bit wave
channel and noise, plus instruments mixed as 8-bit samples at 18 kHz. The arrangement follows the video's scenes.
usage: music.py out.wav SONG [seconds]     songs: town, route, night"""
import re, sys, wave
import numpy as np
RATE, OVER, PCM = 44100, 4, 18157
SR = RATE * OVER
N = dict(zip("C C# D D# E F F# G G# A A# B".split(), range(12)))
def midi(n): return 12 * (int(n[-1]) + 1) + N[n[:-1]]
def hz(m): return 440 * 2 ** ((m - 69) / 12)
CHORDS = {"G": "G2 B3 D4 G4", "Em": "E2 B3 E4 G4", "C": "C2 C4 E4 G4", "D": "D2 A3 D4 F#4", "Am": "A2 A3 C4 E4", "Bm": "B2 B3 D4 F#4", "A": "A2 A3 C#4 E4",
          "F#m": "F#2 A3 C#4 F#4", "Dm7": "D2 A3 C4 F4", "G7": "G2 B3 D4 F4", "CM7": "C2 G3 B3 E4", "Am7": "A2 G3 C4 E4", "Em7": "E2 G3 B3 D4", "FM7": "F2 A3 C4 E4"}
# Each part is eight bars: the chords, then eight eighth-notes a bar. A note, - to hold it, . to rest.
SONGS = {
    "town": dict(bpm=98, swing=0.12, lead="flute", arp="harp", bass="soft", kit="light", close="G4 B4 D5 G5 B5 D6 G6",   # a cosy village
        verse=("G Em C D G Em Am D", """D5 - B4 - G4 - A4 B4|G4 - - - E4 - G4 -|C5 - E5 - D5 - C5 -|A4 - - - . . A4 B4|
            D5 - G5 - F#5 - D5 -|E5 - - - B4 - D5 -|C5 - B4 - A4 - C5 -|B4 - A4 - - - . ."""),
        lift=("C D Bm Em C D G G", """E5 - - G5 - - E5 -|F#5 - - A5 - - F#5 -|D5 - F#5 - D5 - B4 -|E5 - - - G5 - E5 -|
            E5 - D5 - C5 - E5 -|F#5 - E5 - D5 - F#5 -|G5 - - - D5 - B4 -|G5 - - - - - . ."""),
        snow=("G Em C D Em C D G", """. . D5 - - - B4 -|. . G4 - - - B4 -|. . E5 - - - C5 -|. . D5 - - - A4 -|
            . . B4 - - - G4 -|. . E5 - - - G5 -|. . F#5 - - - D5 -|. . G5 - - - - -""")),
    "route": dict(bpm=142, swing=0, lead="brass", arp="pulse", bass="drive", kit="full", close="D4 F#4 A4 D5 F#5 A5 D6",    # setting off on an adventure
        verse=("D A Bm G D A G A", """D5 - - A4 D5 - E5 F#5|E5 - - C#5 A4 - - -|F#5 - - D5 F#5 - G5 A5|B5 - A5 - G5 - F#5 -|
            A5 - - F#5 D5 - F#5 -|E5 - - C#5 E5 - F#5 -|G5 - F#5 - E5 - D5 -|E5 - - - - - . ."""),
        lift=("G A F#m Bm G A D D", """B5 - - - A5 - G5 -|A5 - - - C#6 - A5 -|A5 - F#5 - C#5 - F#5 -|B5 - - - F#5 - D5 -|
            G5 - A5 - B5 - D6 -|C#6 - B5 - A5 - E5 -|F#5 - A5 - D6 - - -|D6 - - - - - . ."""),
        snow=("Bm G D A Bm G A D", """. . F#5 - - - D5 -|. . D5 - - - B4 -|. . A5 - - - F#5 -|. . E5 - - - C#5 -|
            . . F#5 - - - B5 -|. . G5 - - - D5 -|. . E5 - - - A5 -|. . D5 - - - - -""")),
    "night": dict(bpm=84, swing=0.16, lead="mellow", arp="keys", bass="soft", kit="lofi", close="C4 E4 G4 B4 E5 G5 B5",      # mellow, late in the evening
        verse=("Dm7 G7 CM7 Am7 Dm7 G7 Em7 Am7", """. A4 C5 - D5 - - -|B4 - - A4 G4 - - -|. G4 B4 - E5 - D5 -|C5 - - - - - A4 -|
            . F5 - E5 D5 - C5 -|D5 - - B4 - - G4 -|. B4 D5 - G5 - E5 -|E5 - - - C5 - . ."""),
        lift=("FM7 Em7 Dm7 CM7 FM7 Em7 Dm7 G7", """A5 - - G5 E5 - C5 -|B4 - D5 - G5 - - -|F5 - - E5 D5 - A4 -|G4 - B4 - E5 - - -|
            A5 - - G5 E5 - G5 -|G5 - E5 - D5 - B4 -|D5 - F5 - A5 - C6 -|B5 - - - G5 - . ."""),
        snow=("FM7 Em7 Dm7 CM7 FM7 G7 CM7 CM7", """. . E5 - - - C5 -|. . D5 - - - B4 -|. . F5 - - - A4 -|. . E5 - - - G4 -|
            . . A5 - - - E5 -|. . D5 - - - B4 -|. . G5 - - - E5 -|. . B5 - - - - -""")),
}


def note(kind, f, secs, vol):
    """One note. Pulse and wave come from the sound chip; the rest are the sampled instruments."""
    n = int(secs * SR); t = np.arange(n) / SR; p = 2 * np.pi * f * t
    gate = np.clip(t / 0.002, 0, 1) * np.clip((secs - t) / 0.008, 0, 1)
    vib = lambda depth, rate=5.2: depth * f / rate * -np.cos(2 * np.pi * rate * t) * np.clip(t * 3 - 0.7, 0, 1)
    env = lambda d: np.round(15 * np.exp(-np.floor(t * 64) / 64 / d)) / 15     # the chip changes volume in steps
    pulse = lambda duty, v=0.0: np.where((f * t + vib(v) / 6.283) % 1 < duty, 1.0, -1.0) - (2 * duty - 1)
    if kind == "pulse": w = pulse(0.25) * env(0.13)
    elif kind == "bell": w = pulse(0.5) * env(0.35)
    elif kind == "wave": w = np.round((1 - 4 * np.abs((f * t) % 1 - 0.5)) * 7.5) / 7.5 * np.exp(-t / 1.0)
    elif kind == "flute": q = p + vib(0.012); w = (np.sin(q) + 0.28 * np.sin(2 * q) + 0.10 * np.sin(3 * q)) * np.clip(t / 0.035, 0, 1) * (0.8 + 0.2 * np.exp(-t / 0.2))
    elif kind == "harp": w = sum(np.sin(k * p) / k ** 1.3 * np.exp(-t * (2.2 + 1.6 * k)) for k in range(1, 7))
    elif kind == "keys": w = np.sin(p + 1.3 * np.exp(-t / 0.35) * np.sin(p)) * np.exp(-t / 0.9) + 0.12 * np.sin(p * 7) * np.exp(-t / 0.05)
    elif kind == "mellow": q = p + vib(0.008); w = (np.sin(q) - np.sin(3 * q) / 9 + np.sin(5 * q) / 25) * np.clip(t / 0.02, 0, 1) * np.exp(-t / 1.6)
    elif kind == "brass": w = pulse(0.25, 0.007) * env(1.1) * 0.6 + 0.4 * sum(np.sin(k * p * 1.003) / k for k in range(1, 9)) * np.clip(t / 0.03, 0, 1)
    elif kind == "strings": w = sum(np.sin(k * p * d) / k ** 1.5 for k in range(1, 7) for d in (0.997, 1.003)) * 0.5 * np.clip(t / 0.15, 0, 1) * np.clip((secs - t) / 0.12, 0, 1)
    return w * vol * gate
SAMPLED = {"flute", "harp", "keys", "mellow", "strings"}
_noise = np.repeat(np.random.default_rng(3).choice([-1.0, 1.0], 60000), 9)


def hit(kind, vol):
    if kind == "kick": t = np.arange(int(0.13 * SR)) / SR; return np.sin(2 * np.pi * (48 * t + 3.4 * (1 - np.exp(-t / 0.022)))) * np.exp(-t / 0.05) * vol
    secs, d = {"snare": (0.13, 0.042), "rim": (0.04, 0.010), "hat": (0.03, 0.009), "open": (0.10, 0.045)}[kind]
    n = int(secs * SR); t = np.arange(n) / SR; w = _noise[:n] * np.exp(-t / d)
    if kind in ("hat", "open"): w = np.diff(w, prepend=0) * 1.5
    if kind == "snare": w = w * 0.75 + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.03)
    return w * vol
# sixteen steps a bar: k kick, s snare, r rim, h hat, o open hat
KITS = {"light": ("k.......k.......", "....r.......r...", "h.h.h.h.h.h.h.h."), "full": ("k.....k.k.......", "....s.......s..s", "h.hhh.hhh.hhh.o."),
        "lofi": ("k......k..k.....", "....s.......s...", "h...h.h.h...h.h.")}
LEVEL = {"light": dict(k=.20, r=.10, h=.028), "full": dict(k=.30, s=.15, h=.035, o=.05), "lofi": dict(k=.30, s=.11, h=.03)}


def compose(song, total, scenes):
    """scenes: [(start second, kind)], kinds intro, verse, lift, wait, snow, end. The tempo is nudged so the snow scene lands on a bar line."""
    g = SONGS[song]; snow = next(t for t, k in scenes if k == "snow"); end = next(t for t, k in scenes if k == "end")
    bar = snow / round(snow / (240 / g["bpm"])); e = bar / 8
    size = int((total + 1) * SR); chip, pcm = np.zeros((2, size)), np.zeros((2, size))
    def add(kind, at, w, pan=0.0):
        i = int(at * SR); w = w[:max(0, size - i)]; out = pcm if kind in SAMPLED else chip
        for c, v in enumerate((1 - max(0, pan), 1 + min(0, pan))): out[c][i:i + len(w)] += w * v
    when = lambda i: (i + (g["swing"] * 2 if i % 2 == 1 else 0)) * e            # i counts eighth-notes
    b, seen, prev = 0, 0, None
    while b * bar < end - bar * 0.5:
        at = b * bar; kind = [k for t, k in scenes if t <= at + bar * 0.5][-1]; part = kind if kind in ("snow", "lift") else "verse"
        if part != prev: seen, prev = 0, part
        ch = [midi(x) for x in g[part][0].split()[seen % 8:][0:1] for x in CHORDS[x].split()]
        mel = [x.split() for x in re.split(r"\|\s*", g[part][1].strip())][seen % 8]; calm = kind in ("intro", "wait", "snow")
        # chords
        if g["arp"] == "keys":
            for i, l in ((0, 3), (3, 5)) if not calm else ((0, 8),):
                for j, m in enumerate(ch[1:]): add("keys", at + when(i) + j * 0.012, note("keys", hz(m), l * e, 0.095), 0.25)
        else:
            k = "bell" if g["arp"] == "pulse" and kind == "snow" else g["arp"]; fast = g["arp"] == "pulse" and not calm
            for i in range(16 if fast else 8):
                m = ch[1 + [0, 1, 2, 1][i % 4]] + (12 if (calm and k != "harp") or i % 8 > 3 else 0)
                add(k, at + (i * e / 2 if fast else when(i)), note(k, hz(m), e * (0.48 if fast else 2.2 if k == "harp" else 0.95), {"harp": 0.13, "bell": 0.05}.get(k, 0.075)), 0.35)
        if song == "route" or kind in ("lift", "snow"):
            for j, m in enumerate(ch[1:]): add("strings", at, note("strings", hz(m), bar, 0.035 if not calm else 0.045), -0.3)
        # bass
        if calm: add("wave", at, note("wave", hz(ch[0]), bar * 0.96, 0.24))
        elif g["bass"] == "drive":
            for i, o in enumerate((0, 0, 12, 0, 0, 12, 0, 7)): add("wave", at + i * e, note("wave", hz(ch[0] + o), e * 0.8, 0.30))
        else:
            for i, o, l in ((0, 0, 2.6), (3, 0, 0.9), (4, 7, 1.8), (6, 12, 1.6)): add("wave", at + when(i), note("wave", hz(ch[0] + o), l * e, 0.27))
        # melody, with an echo, and a lower voice in the big moments
        i = 0
        while i < 8 and kind not in ("intro", "wait"):
            n = 1
            if mel[i] != ".":
                while i + n < 8 and mel[i + n] == "-": n += 1
                m = midi(mel[i]); voice = {"town": "harp", "route": "bell", "night": "keys"}[song] if kind == "snow" else g["lead"]
                up, vol = (12, 0.27 if voice == "harp" else 0.15) if kind == "snow" else (0, {"brass": 0.15, "flute": 0.21, "mellow": 0.25}[voice])
                long = max(n * e, 1.3) if kind == "snow" else n * e * 0.94
                for k, v in enumerate((1, 0.34, 0.13) if kind == "snow" else (1, 0.2)): add(voice, at + when(i) + k * 1.5 * e, note(voice, hz(m + up), long, vol * v), (-0.1, 0.4, -0.4)[k])
                if kind == "lift":
                    low = max([c + o for c in ch[1:] for o in (0, 12) if c + o < m - 2] or [m - 12]); add(voice, at + when(i), note(voice, hz(low), long, vol * 0.42), 0.3)
            i += n
        if not calm:
            for row in KITS[g["kit"]]:
                for i, c in enumerate(row):
                    if c != ".": add("drum", at + when(i / 2 if i % 2 else i // 2), hit(dict(k="kick", s="snare", r="rim", h="hat", o="open")[c], LEVEL[g["kit"]][c]))
        b += 1; seen += 1
    at = b * bar; voice = {"town": "harp", "route": "bell", "night": "keys"}[song]; close = [midi(x) for x in g["close"].split()]
    for i, m in enumerate(close): add(voice, at + i * max(e / 2, 0.11), note(voice, hz(m), 3.0, 0.13), (i - 3) / 8)
    for m in close[:3]: add("strings", at, note("strings", hz(m), 3.4, 0.05), -0.2)
    add("wave", at, note("wave", hz(close[0] - 24), 3.0, 0.28))
    n = int(total * RATE); f = np.fft.rfftfreq(n, 1 / RATE)
    low = lambda x, cut, q=4: np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (f / cut) ** (2 * q)), n)
    down = lambda x: np.convolve(x, np.ones(OVER) / OVER, "same")[::OVER][:n]
    t = np.arange(n) / RATE; hold = (np.floor(t * PCM) / PCM * RATE).astype(int); st = []
    for c in range(2):
        s = low(down(pcm[c]), PCM * 0.42)[hold]; s = np.round(s * 127) / 127     # the console's 8-bit, 18 kHz sample playback
        st.append(low(s + down(chip[c]), 8500, 2))
    st = np.stack(st, 1); st -= st.mean(0); st *= (np.clip(t / 0.03, 0, 1) * np.clip((total - t) / 1.2, 0, 1))[:, None]
    return st / np.abs(st).max() * 0.8, bar


def write(path, song, total, scenes):
    st, bar = compose(song, total, scenes)
    with wave.open(path, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE); w.writeframes((st * 32767).astype("<i2").tobytes())
    return 240 / bar


if __name__ == "__main__":
    s = float(sys.argv[3]) if len(sys.argv) > 3 else 60
    write(sys.argv[1], sys.argv[2], s, [(0, "intro"), (s * .08, "verse"), (s * .4, "lift"), (s * .7, "snow"), (s - 4, "end")])
