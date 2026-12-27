"""Saved chats from end to end: the ROM in headless mGBA works the menus against the bridge's mock model. No network.
usage: test_chats.py [folder for screenshots]"""
import json, os, re, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, "tools")
import bridge as B
SHOTS = sys.argv[1] if len(sys.argv) > 1 else None
CHATS = ["press:SELECT", "frames:20", *["press:UP"] * 3, "press:A", "frames:40"]  # third from the bottom of the menu
NEW = ["press:SELECT", "frames:20", *["press:UP"] * 4, "press:A", "frames:30"]


def play(folder, *steps, port=[5650], extra=()):
    """Start a bridge and a GBA, run the steps, stop both. Returns the screens asked for with "text", and the bridge's output."""
    port[0] += 1; log = tempfile.TemporaryFile("w+")
    b = subprocess.Popen([sys.executable, "tools/bridge.py", "--backend", "mock", "--port", str(port[0]), "--chats", folder, *extra], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            log.seek(0)
            if "Waiting" in log.read(): break
            assert b.poll() is None, "the bridge stopped"; time.sleep(0.1)
        r = subprocess.run(["build/harness", "rom/token-boy.gba", "online:1", "until:1:600", *steps], env={**os.environ, "GBA_LINK_PORT": str(port[0])}, capture_output=True, text=True, timeout=120)
    finally: b.terminate(); b.wait()
    log.seek(0); out = log.read()
    assert r.returncode == 0 and "Traceback" not in out, (r.stderr, out)
    return r.stdout.split("====\n")[:-1], out
def shot(n): return [f"shot:{SHOTS}/{n}.png"] if SHOTS else []
def flat(s): return " ".join(s.split())
def files(d): return sorted(f for f in os.listdir(d)) if os.path.isdir(d) else []


def main(drawn):
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, "chats")
        s, _ = play(c, *CHATS, "text"); assert "no saved chats yet" in s[0] and not files(c), s; print("ok  nothing saved yet")

        s, _ = play(c, "kbd:^alpha question|", "turn:1", "kbd:draw a cat|", "mode:4", "pics:1", "frames:20", "press:B", "turn:2", *NEW, "kbd:bravo question|", "turn:3", "text",
                    *CHATS, "text", *shot("list"), "press:DOWN", "press:A", "frames:260", "text", *shot("opened"), "kbd:third thing|", "turn:4", "text")
        assert "turn 1. You said: \"bravo question" in flat(s[0]), s[0]                                # a new chat starts from nothing
        assert re.search(r"\*bravo question +\d\d:\d\d", s[1]) and " alpha question" in s[1], s[1]   # newest first, the open one marked
        assert "alpha question" in s[2] and "[picture: see the menu]" in s[2] and "bravo" not in s[2].split("SPACE")[0], s[2]
        assert "turn 3. You said: \"third thing" in flat(s[3]), s[3]                                  # it carries on where it was
        assert len(files(c)) == 2 and all(os.stat(os.path.join(c, f)).st_mode & 0o777 == 0o600 for f in files(c)) and os.stat(c).st_mode & 0o777 == 0o700
        drawn += [f for n in files(c) for _, f in json.load(open(os.path.join(c, n)))["pictures"]]
        print("ok  two chats, listed, reopened and continued, files private")

        s, _ = play(c, *CHATS, "text", "press:A", "frames:260", "text", "press:SELECT", "frames:20", "press:DOWN", "press:A", "mode:4", "frames:10", *shot("picture"), "press:B", "frames:10",
                    *CHATS, "press:DOWN", "press:A", "frames:80", "text", "kbd:^back again|", "turn:1", "text")
        assert "alpha question" in s[0].split("bravo")[0], s[0]                                       # used last, so now first
        assert "third thing" in s[1] and "bravo question" in s[2] and "third thing" not in s[2], s
        assert "turn 2. You said: \"back again" in flat(s[3]), s[3]; print("ok  still there after a restart, with the picture")

        s, _ = play(c, *CHATS, "press:A", "frames:80", *CHATS, "press:SELECT", "frames:20", "text", *shot("delete"), "press:A", "frames:40", "text", "press:SELECT", "frames:20", "press:DOWN", "press:A", "frames:60", "text",
                    "press:B", "frames:20", "text", "kbd:^after delete|", "turn:1", "text")
        assert "Delete bravo question?" in s[0] and "bravo question" in s[1], s                       # "Keep it" is the first choice
        assert "bravo" not in s[2].split("SAVED")[1] and "alpha question" in s[2] and "back again" not in s[3], s
        assert "turn 1. You said: \"after delete" in flat(s[4]), s[4]
        assert len(files(c)) == 2 and not any("bravo" in open(os.path.join(c, f)).read() for f in files(c)); print("ok  deleted for good, including the one on screen")

        open(os.path.join(c, "broken.json"), "w").write("{"); json.dump({"id": "x"}, open(os.path.join(c, "odd.json"), "w"))
        s, out = play(c, *CHATS, "text"); assert "alpha question" in s[0] and out.count("cannot be read") == 2, (s, out); print("ok  damaged files are skipped, not fatal")

        e = os.path.join(d, "none"); s, _ = play(e, "kbd:^only here|", "turn:1", *NEW, *CHATS, "text", extra=["--no-save"])
        assert "only here" in s[0].split("SAVED")[1] and not os.path.exists(e), s; print("ok  --no-save writes nothing")

        long = B.Chats(c).new(); long.update(updated=time.time() + 60, model="gone-model")
        for i in range(60): long["messages"] += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i} " + "some words here " * 12}]
        os.makedirs(c, exist_ok=True); json.dump(long, open(os.path.join(c, long["id"] + ".json"), "w"))
        s, _ = play(c, *CHATS, "press:A", "frames:200", "text", "press:SELECT", "frames:20", "press:DOWN", "press:A", *["press:L"] * 12, "frames:20", "text", "press:B", "kbd:^next|", "turn:1", "text")
        assert "some words here" in s[0] and "earlier part not shown" in s[1] and "turn 61." in flat(s[2]), s; print("ok  a long chat shows its end and keeps all of it")

        for i in range(40): x = dict(long, id=f"many{i}", updated=1000 + i, messages=[{"role": "user", "content": f"chat number {i} with a long title"}, {"role": "assistant", "content": "x"}]); json.dump(x, open(os.path.join(c, f"many{i}.json"), "w"))
        s, _ = play(c, *CHATS, "press:UP", "text", "press:A", "frames:80", "text"); 
        assert "chat number" in s[1] and ("1970" in s[0] or "1969" in s[0]), s; print("ok  more chats than the menu holds")


if __name__ == "__main__":
    drawn = []
    try: main(drawn)
    finally: [os.remove(os.path.join("out", "pictures", f)) for f in drawn]  # the test's own pictures
