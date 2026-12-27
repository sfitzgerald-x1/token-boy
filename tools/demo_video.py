"""Record the demo video: a scripted chat with real models, drawn inside a Game Boy Advance. usage: demo_video.py [record] [render]"""
import json, os, re, subprocess, sys, time
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import music, typing_cost as T
REC, OUT, W, H, FPS = "build/demo.raw", "out/token-boy-demo.mp4", 2560, 1440, 30
Q1, Q2 = "draw an ai living inside a game boy", "write a four line poem about it"
Q3 = "draw a game boy scene with a character walking the woods on a snowy night"


def buttons(msg):
    """The presses a person would make on the grid keyboard, taking a suggestion whenever it is the wanted word."""
    x = y = 0; t = ""; out = []
    def go(name, n): out.extend([f"press:{name}"] * n)
    while t != msg:
        s, k = T.sug(t)
        hit = next((i for i, w in enumerate(s) if msg.startswith(t[:len(t) - k] + w) and not msg[len(t) - k + len(w):][:1].isalpha()), None)
        if hit is not None:
            go("LR"[hit], 1); t = t[:len(t) - k] + s[hit]
            if t != msg: t += " "
            continue
        c = msg[len(t)]; tx, ty = (None, 3) if c == " " else (T.KEYS.index(c) % 10, T.KEYS.index(c) // 10)
        d = (ty - y) % 4; go("DOWN", d) if d <= 2 else go("UP", 4 - d); y = ty
        if c == " ":
            if x < 2: go("RIGHT", 1); x = 3
            elif 5 <= x < 7: go("LEFT", 1); x = 3
            elif x >= 7: go("LEFT", 2); x = 3
        else:
            d = (tx - x) % 10; go("RIGHT", d) if d <= 5 else go("LEFT", 10 - d); x = tx
        go("A", 1); t += c
    return out


def record():
    port = "5641"; env = {**os.environ, "GBA_LINK_PORT": port, "GBA_REC": REC}
    if os.path.exists("build/last-model"): os.remove("build/last-model")
    log = open("build/demo-bridge.log", "w+")
    b = subprocess.Popen([sys.executable, "tools/bridge.py", "--port", port, "--model", "gpt-6.3-astra"], stdout=log, stderr=subprocess.STDOUT)
    try:
        while "Waiting" not in open("build/demo-bridge.log").read(): time.sleep(0.3); assert b.poll() is None, "bridge died"
        import bridge as B
        B.load_keys(); r = B.River(None).names; gpt = 9  # GPT models come first, then River's
        hop = gpt + r.index("moonshotai/Kimi-K3.1-Pro")  # Astra is first in the menu
        to = lambda way: ["press:SELECT", "frames:50", "press:A", "frames:70", *[f"press:{way}", "frames:5"] * hop, "frames:35", "press:A", "frames:80"]
        s = ["online:1", "until:1:600", "pace:16667", "rec:2", "mark:The real ROM, running in an emulator", "frames:130",
             "mark:Typing with the buttons, L and R take the suggested words", *buttons(Q1), "frames:40", "press:START",
             "mark:GPT 6.3 Astra is drawing (sped up 16x)", "frames:60", "rec:32", "mode:4", "rec:2",
             "mark:+The picture arrives over the link port", "pics:1", "mark:+240 x 160 pixels, 256 colours", "frames:230", "mark:+Drawn by GPT 6.3 Astra", "press:B", "turn:1:3000", "frames:60",
             "mark:Changing model from the menu", *to("DOWN"),
             "mark:+Typing on the Mac's keyboard", "slow:^" + Q2, "frames:30", "kbd:|", "mark:+Kimi K3.1 Pro, on River", "turn:2:4000", "frames:330",
             "mark:Back to Astra", *to("UP"),
             "mark:+One more picture", "slow:" + Q3, "frames:30", "kbd:|", "mark:GPT 6.3 Astra is drawing (sped up 16x)", "frames:60", "rec:32", "mode:4", "rec:2",
             "mark:+A walk in the snowy woods, by GPT 6.3 Astra", "pics:2", "frames:420", "report"]
        p = subprocess.run(["build/harness", "rom/token-boy.gba", *s], env=env); print("harness exit", p.returncode)
    finally: b.terminate(); b.wait()
    print(open("build/demo-bridge.log").read()); return p.returncode


# ---- drawing: a photo-style console image (generated, assets/shell-indigo.png) with the recorded screen set into it ----
SHELL, K = "assets/shell-indigo.png", 4  # K: output pixels per GBA pixel
DPAD = (205, 433)                              # positions in the shell image
ROUND = {0: (1392, 395, 58), 1: (1263, 471, 58), 3: (283, 654, 30), 2: (283, 744, 30)}  # A B START SELECT
ARMS = {4: (1, 0), 5: (-1, 0), 6: (0, -1), 7: (0, 1)}
SHOULDER = {9: (50, 100, 370, 235), 8: (1170, 100, 1490, 235)}


def font(n): return ImageFont.truetype("/System/Library/Fonts/SFNSRounded.ttf" if os.path.exists("/System/Library/Fonts/SFNSRounded.ttf") else "/System/Library/Fonts/Helvetica.ttc", n)
def lcd(px):
    """The look of the original reflective screen: its weak, overlapping primaries, and a faint gap between pixels."""
    v = (px / 255.0) ** 2.2
    m = np.array([[.82, .24, -.06], [.125, .665, .21], [.195, .075, .73]])  # widely used AGB-001 colour measurement
    v = np.clip(0.94 * v @ m.T, 0, 1) ** (1 / 2.2)
    v = 0.035 + v * 0.95                        # it never gets fully black
    v = v.repeat(K, 0).repeat(K, 1)
    v[K - 1::K] *= 0.93; v[:, K - 1::K] *= 0.93
    return (v * 255).astype("u1")


def setup():
    """Scale the shell so the screen is an exact multiple of 240x160, and find the pieces that can be pressed."""
    im = Image.open(SHELL).convert("RGB"); a = np.asarray(im).astype(int)
    g = (a[..., 1] > 150) & (a[..., 0] < 110) & (a[..., 2] < 110); ys, xs = np.where(g)
    x0, x1, y0, y1 = np.percentile(xs, 1), np.percentile(xs, 99), np.percentile(ys, 1), np.percentile(ys, 99)
    x0, x1 = xs[(ys > y0) & (ys < y1)].min(), xs.max(); y0, y1 = ys.min(), ys.max()
    z = 160 * K / (y1 - y0 - 2)
    a[y0 - 4:y1 + 5, x0 - 4:x1 + 5] = (9, 9, 11)
    lum = a.mean(-1); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; masks = {}
    from PIL import ImageFilter
    soft = lambda m: Image.fromarray((m * 255).astype("u1")).filter(ImageFilter.GaussianBlur(2.5))
    for n, (x, y, r) in ROUND.items(): masks[n] = soft(((xx - x) ** 2 + (yy - y) ** 2 < r * r) & (lum > 95))
    for n, (dx, dy) in ARMS.items():
        u, v = (xx - DPAD[0]) * dx + (yy - DPAD[1]) * dy, np.abs((xx - DPAD[0]) * dy + (yy - DPAD[1]) * dx)
        masks[n] = soft((u > 22) & (u < 110) & (v < 40) & (lum > 95))
    for n, (l, t, r, b) in SHOULDER.items(): masks[n] = soft((xx > l) & (xx < r) & (yy > t) & (yy < b) & (lum > 120))
    size = (round(im.width * z), round(im.height * z)); big = lambda i: i.resize(size, Image.LANCZOS)
    sh = np.asarray(big(Image.fromarray(a.astype("u1")))).astype("f4")
    cx, cy = (x0 + x1 + 1) / 2 * z, (y0 + y1 + 1) / 2 * z
    # canvas: console centred, the edge colour carried out to the frame
    canvas = np.zeros((H, W, 3), "f4") + np.median(sh[:8].reshape(-1, 3), 0); ox, oy = (W - size[0]) // 2, TOP
    ys0, ys1 = max(0, -oy), min(size[1], H - oy); canvas[oy + ys0:oy + ys1, max(ox, 0):max(ox, 0) + min(size[0], W)] = sh[ys0:ys1, max(-ox, 0):max(-ox, 0) + min(size[0], W)]
    out = {}
    for n, m in masks.items():
        f = np.zeros((H, W), "f4"); f[oy + ys0:oy + ys1, max(ox, 0):max(ox, 0) + min(size[0], W)] = np.asarray(big(m))[ys0:ys1, max(-ox, 0):max(-ox, 0) + min(size[0], W)] / 255
        out[n] = f[..., None]
    return canvas, out, (round(cx + ox - 120 * K), round(cy + oy - 80 * K))


TOP, SHOT = -100, {}
def base(keys):
    if not SHOT: SHOT["c"], SHOT["m"], SHOT["at"] = setup()
    if keys not in SHOT:
        im = SHOT["c"].copy()
        for n in range(10):
            if keys >> n & 1: m = SHOT["m"][n] * 0.85; im = im * (1 - m) + (im * 0.45 + np.array([255, 176, 40]) * 0.5) * m
        SHOT[keys] = np.clip(im, 0, 255).astype("u1")
    return SHOT[keys]
def screen(i):
    n = 4 + 240 * 160 * 4
    with open(REC, "rb") as f: f.seek(i * n); r = f.read(n)
    return int.from_bytes(r[:4], "little"), np.frombuffer(r, "u1", offset=4).reshape(160, 240, 4)[:, :, :3]
def caption(im, cap):
    if not cap: return im
    if cap not in SHOT:
        f = font(46); w = int(f.getlength(cap)) + 80; p = Image.new("RGBA", (w, 84)); d = ImageDraw.Draw(p)
        d.rounded_rectangle((0, 0, w - 1, 83), 42, (12, 12, 18, 225)); d.text((w // 2, 41), cap, (244, 242, 250), f, anchor="mm"); SHOT[cap] = p
    p = SHOT[cap]; im.paste(p, ((W - p.width) // 2, H - 100), p); return im
def render_one(a):
    i, cap, zoom = a; keys, px = screen(i)
    im = base(keys).copy(); x, y = SHOT["at"]; im[y:y + 160 * K, x:x + 240 * K] = lcd(px); im = Image.fromarray(im)
    if zoom > 1.001:
        w, h = W / zoom, H / zoom; t = (zoom - 1) / (ZOOM - 1); cx, cy = W / 2 + (x + 120 * K - W / 2) * t, H / 2 + (y + 80 * K + 30 - H / 2) * t
        l, u = min(max(cx - w / 2, 0), W - w), min(max(cy - h / 2, 0), H - h); im = im.resize((W, H), Image.LANCZOS, (l, u, l + w, u + h))
    return caption(im, cap).tobytes()
def card(lines, secs):
    im = Image.new("RGB", (W, H), (12, 12, 16)); d = ImageDraw.Draw(im); y = H // 2 - sum(s + 50 for _, s, _ in lines) // 2 + 40
    for t, s, c in lines: d.text((W // 2, y), t, c, font(s), anchor="mm"); y += s + 50
    return [im.tobytes()] * int(secs * FPS)
ZOOM, LEAD, END = 1.6, 1.5, 4.5  # seconds held at the start, and for the end card
def plan():
    n = os.path.getsize(REC) // (4 + 240 * 160 * 4); marks = [l.rstrip("\n").split("\t") for l in open(REC + ".marks")]; j, z, out = -1, 1.0, []
    for i in range(n):
        while j + 1 < len(marks) and int(marks[j + 1][0]) <= i: j += 1
        cap = marks[j][1] if j >= 0 else ""; close = cap.startswith("+")
        z += ((ZOOM if close else 1.0) - z) * 0.11      # ease the camera in and out
        out.append((i, cap.lstrip("+"), z))
    return out
def render():
    frames = plan(); frames = frames[:1] * int(LEAD * FPS) + frames   # hold on the console before anything happens
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "27", "-preset", "slow", "-vf", "scale=1920:1080:flags=lanczos", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "build/silent.mp4"], stdin=subprocess.PIPE)
    w, g, t = (240, 238, 250), (160, 156, 190), (120, 220, 200)
    with Pool(8) as p:
        for f in p.imap(render_one, frames, 8): ff.stdin.write(f)
    for f in card([("token-boy", 130, w), ("Pictures, a model menu, word suggestions,", 60, t), ("and a tiny story model on the GBA itself", 60, t), ("github.com/sfitzgerald-x1/token-boy", 60, w)], END): ff.stdin.write(f)
    ff.stdin.close(); code = ff.wait(); total = len(frames) / FPS + END; print("ffmpeg exit", code, len(frames), "frames,", round(total, 1), "seconds")
    return code or sound(OUT, os.environ.get("SONG", "night"), total)


def sound(out, song, total):
    """Add the music to build/silent.mp4, following the scenes."""
    scenes, kinds = [(0, "intro")], {"Typing with": "verse", "GPT": "wait", "+240": "lift", "Changing": "verse", "+Kimi": "lift", "Back to": "verse", "+A walk": "snow"}
    for f, c in (l.rstrip("\n").split("\t") for l in open(REC + ".marks")): scenes += [(LEAD + int(f) / FPS, k) for s, k in kinds.items() if c.startswith(s)]
    wav = f"build/music-{song}.wav"; print(f"{song}: {music.write(wav, song, total, scenes + [(total - END, 'end')]):.0f} beats a minute")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "build/silent.mp4", "-i", wav, "-c:v", "copy", "-af", "loudnorm=I=-18:TP=-2:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out])
    print("sound exit", r.returncode); return r.returncode


if __name__ == "__main__":
    what = sys.argv[1:] or ["record", "render"]
    if "record" in what and record(): sys.exit(1)
    if "render" in what: sys.exit(render())
