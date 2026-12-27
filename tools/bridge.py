#!/usr/bin/env python3
"""Link-port bridge: the GBA sends a line of text, this program asks a hosted model and streams the reply back.
Credentials stay here; the GBA and the ROM never see them.

  bridge.py                        everything available: River (RIVER_API_KEY), Claude (ANTHROPIC_API_KEY or `ant auth login`),
                                   a ChatGPT plan (signed-in Codex CLI) and OpenRouter (OPENROUTER_API_KEY)
  bridge.py --backend river|anthropic|chatgpt|openrouter|mock      just that one; mock needs no network
  bridge.py --backend openai-compatible --base-url URL --model NAME      needs LLM_API_KEY
The OpenRouter models on offer are listed in online-models.txt.

Bytes on the wire. GBA to bridge: ENQ hello, FF new conversation, CAN stop, DC1 list models, DC2 + (32 + n) use model n,
text + ETX a message, DC3 list saved chats, DC4 + (32 + n) open one, EM + (32 + n) delete one. Bridge to GBA: SOH name ETX (after hello or a model change), GS mark name TAB source LF ... ETX model list or, with dates, the chats,
then for a reply: text, US status ETX, SO + 512 palette bytes + 240x160 pixels, NAK text EOT error, EOT end, SYN still working.
An opened chat is SOH name ETX, then RS what the player said, FS a reply, SUB a picture note, NAK a remark, SO its last picture, EOT."""
import argparse, atexit, base64, io, json, os, queue, re, shlex, shutil, signal, socket, subprocess, sys, tempfile, threading, time, unicodedata
import urllib.error, urllib.request

SOH, ETX, EOT, ENQ, FF, SO, DC1, DC2, DC3, DC4, NAK, SYN, CAN, EM, SUB, FS, GS, RS, US = 1, 3, 4, 5, 12, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26, 28, 29, 30, 31
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM = ("You are chatting with someone typing on a Game Boy Advance. The screen shows 28 columns by 17 rows. "
          "Reply in plain ASCII with no markdown, lists or emoji. Keep it under 60 words unless asked for more. ")
SYSTEM_TOOL = SYSTEM + ("When the user asks for a picture, make one with your image tool in 3:2 landscape, bold and simple enough to read at "
                        "240x160 pixels, never draw with text characters, and say at most one short sentence about it. You have no other tools; just talk.")
SYSTEM_TAG = SYSTEM + ("When, and only when, the user asks for a picture, include <draw>a detailed description of the picture</draw> once in "
                       "your reply, plus at most one short sentence; it will be drawn and shown to them. You have no other tools; just talk.")
SYSTEM_PLAIN = SYSTEM + "You cannot send pictures and have no tools; just talk."
SYSTEM_IMAGE = SYSTEM + "Make a picture only when asked for one, in 3:2 landscape, bold and simple enough to read at 240x160 pixels."
FOLD = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                      "\u2026": "...", "\u2022": "-", "\u00a0": " ", "\u00d7": "x", "\u00df": "ss", "\u20ac": "EUR", "\t": " "})


KEYS = ("RIVER_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY")


def load_keys():
    """Keys come from the environment, or from lines like RIVER_API_KEY=... in ~/.env, which win. Nothing else in that file is used."""
    try: lines = open(os.path.expanduser("~/.env")).read().splitlines()
    except OSError: return
    for l in lines:
        m = re.match(r"\s*(?:export\s+)?(\w+)=(.*)", l)
        if m and m[1] in KEYS:
            try: v = shlex.split(m[2], comments=True)
            except ValueError: continue
            if v: os.environ[m[1]] = v[0]


def clean(s):
    """Error text safe to print and to send to the screen: some services echo part of the key back."""
    s = str(s)
    for k in KEYS:
        if len(os.environ.get(k, "")) > 7: s = s.replace(os.environ[k], "[key]")
    return re.sub(r"\b(sk|rk|pk|key)-[\w*.-]{6,}", "[key]", s)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a): return None  # urllib would carry the key along to the new address
fetch = urllib.request.build_opener(NoRedirect).open


def ascii_only(s):
    s = unicodedata.normalize("NFKD", s.translate(FOLD))
    return "".join(c if c == "\n" or " " <= c <= "~" else "" if unicodedata.combining(c) or ord(c) in (0x200D, 0xFE0F, 13) else "?" for c in s)


def gba_picture(data):
    """Any image file to 512 bytes of GBA palette and 240x160 palette indices, dithered."""
    from PIL import Image, ImageOps
    im = Image.open(io.BytesIO(data))
    if im.mode in ("RGBA", "LA", "P"): im = im.convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    im = im.convert("RGB")
    r = im.width / im.height
    im = ImageOps.fit(im, (240, 160), Image.LANCZOS) if 1.3 < r < 1.8 else ImageOps.pad(im, (240, 160), Image.LANCZOS, "black")
    pal = (im.quantize(256, Image.MEDIANCUT, dither=Image.Dither.NONE).getpalette() + [0] * 768)[:768]
    five = [min(31, (c * 31 + 127) // 255) for c in pal]  # the screen has 5 bits a channel, so dither against those exact colours
    five = sum(sorted((five[i:i + 3] for i in range(0, 768, 3)), key=lambda c: 3 * c[0] + 6 * c[1] + c[2]), [])  # darkest first: colour 0 fills the screen while it loads
    ref = Image.new("P", (1, 1)); ref.putpalette([(c << 3) | (c >> 2) for c in five])
    px = im.quantize(palette=ref, dither=Image.Dither.FLOYDSTEINBERG).tobytes()
    out = b"".join((five[i] | five[i + 1] << 5 | five[i + 2] << 10).to_bytes(2, "little") for i in range(0, 768, 3)) + px
    assert len(out) == 512 + 38400
    return out


# A backend has models(), a list of names, and reply(model, history, text, stop), which yields text,
# ("status", word) or ("image", file bytes). history is [{"role", "content"}, ...] and excludes text.
class Mock:
    source = "Mock"
    def __init__(self, a): pass
    def models(self): return ["Mock model", "Mock two"] + [f"Mock spare {i}" for i in range(10)]
    def reply(self, model, history, text, stop):
        if "error" in text.lower(): raise RuntimeError("pretend failure from the mock model")
        if "draw" in text.lower():
            yield ("status", "drawing"); time.sleep(0.5)
            from PIL import Image, ImageDraw
            im = Image.linear_gradient("L").resize((720, 480)); im = Image.merge("RGB", (im, im.transpose(Image.ROTATE_90).resize(im.size), im.transpose(Image.FLIP_TOP_BOTTOM)))
            d = ImageDraw.Draw(im); d.ellipse((240, 100, 480, 340), fill="gold"); d.rectangle((3, 3, 716, 476), outline="white", width=6)
            f = io.BytesIO(); im.save(f, "PNG"); yield ("image", f.getvalue()); yield "Here is your picture."; return
        n = 300 if "long" in text.lower() else 1
        for w in (f"{model}, turn {len(history) // 2 + 1}. You said: \u201c{text}\u201d. Caf\u00e9 na\u00efve \u2014 folded to ASCII. " * n).split(" "):
            if stop.is_set(): return
            time.sleep(0.02)
            yield w + " "


class OpenAICompatible:
    """Any /chat/completions endpoint that streams."""
    source, var, extra, artist = "API", "LLM_API_KEY", {}, False  # artist: another model can draw for this one
    def __init__(self, a):
        self.base = (self.url if hasattr(self, "url") else a.base_url or "").rstrip("/")
        var = self.var
        self.key = os.environ.get(var)
        if not self.key: raise RuntimeError(f"{var} is not set")
        if type(self) is OpenAICompatible and not (a.base_url and a.model): raise RuntimeError("--base-url and --model are required")
        if not self.base.startswith(("https://", "http://127.0.0.1", "http://localhost")): raise RuntimeError("refusing to send a key over plain http")
        self.names, self.draws = [a.model] if type(self) is OpenAICompatible else [], set()
        self.find()
    def find(self): pass
    def models(self): return self.names
    def open(self, path, body, timeout):
        req = urllib.request.Request(self.base + path, body and json.dumps(body).encode(),
                                     {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": "token-boy"})
        try: return fetch(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            try: why = json.loads(e.read())["error"]["message"]
            except Exception: why = e.reason
            raise RuntimeError(f"HTTP {e.code}: {why}") from None
    def reply(self, model, history, text, stop):
        draws = model in self.draws
        body = {"model": model, "stream": True, "max_tokens": 6000 if draws else 1500, **self.extra,
                "messages": [{"role": "system", "content": SYSTEM_IMAGE if draws else SYSTEM_TAG if self.artist else SYSTEM_PLAIN}, *history[-20:], {"role": "user", "content": text}]}
        if draws: body["modalities"] = ["image", "text"]
        with self.open("/chat/completions", body, 120) as r:
            for line in r:
                if stop.is_set(): break
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
                d = json.loads(line[6:])
                if "error" in d: raise RuntimeError(str(d["error"].get("message", "stream error")))
                delta = (d.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"): yield delta["content"]
                for i in delta.get("images") or []:
                    url = i.get("image_url", {}).get("url", "")
                    if url.startswith("data:image/"): yield ("image", base64.b64decode(url.split(",", 1)[1]))


class OpenRouter(OpenAICompatible):
    url, source, var = "https://openrouter.ai/api/v1", "OpenR", "OPENROUTER_API_KEY"
    def find(self):
        self.open("/key", None, 15).read()  # fails here, not mid-chat, if the key is no good
        live = {m["id"]: m for m in json.loads(self.open("/models", None, 20).read())["data"]}
        self.draws = {i for i, m in live.items() if "image" in m.get("architecture", {}).get("output_modalities", [])}
        for l in open(os.path.join(ROOT, "online-models.txt")):
            l = l.split("#")[0].strip()
            if l in live and l not in self.names: self.names.append(l)


class River(OpenAICompatible):
    url, source, var = "https://api.river.ai/v1", "River", "RIVER_API_KEY"
    extra = {"reasoning_effort": "low"}  # Kimi K3.1 otherwise thinks for ten seconds before a short reply
    def find(self):
        ids = [m["id"] for m in json.loads(self.open("/models", None, 15).read())["data"]]
        self.names = sorted((i for i in ids if not re.match(r"river-|.*abliterated", i)), key=lambda i: ("Kimi" not in i, i.split("/")[-1].lower()))


class Claude:
    """Claude through Anthropic's SDK, which finds ANTHROPIC_API_KEY or an `ant auth login` sign-in by itself."""
    source, artist = "Claude", False
    ORDER = ["opus", "sonnet", "haiku", "fable"]
    def __init__(self, a):
        try: import anthropic
        except ImportError: raise RuntimeError("the anthropic package is missing. Run ./setup") from None
        self.sdk, self.c = anthropic, anthropic.Anthropic(timeout=120)
    def models(self):
        """The newest of each family, from the live list."""
        try: live = sorted(self.c.with_options(timeout=15).models.list(), key=lambda m: m.created_at, reverse=True)
        except self.sdk.AuthenticationError: raise RuntimeError("the Anthropic key was not accepted") from None
        except (TypeError, self.sdk.AnthropicError) as e:
            if isinstance(e, self.sdk.APIError): raise
            raise RuntimeError("ANTHROPIC_API_KEY is not set") from None
        self.low, best = set(), {}
        for m in live:
            f = next((f for f in self.ORDER if f in m.id), None)
            if f and f not in best: best[f] = m.id
            if m.capabilities and m.capabilities.effort and m.capabilities.effort.low.supported: self.low.add(m.id)
        return [best[f] for f in self.ORDER if f in best]
    def reply(self, model, history, text, stop):
        ask = {"model": model, "max_tokens": 16000, "system": SYSTEM_TAG if self.artist else SYSTEM_PLAIN,
               "messages": [*history[-20:], {"role": "user", "content": text}]}
        if model in self.low: ask["output_config"] = {"effort": "low"}
        # if a safety filter wrongly stops one of these, the API retries on another Claude model within the same call
        if "haiku" not in model: ask.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            with self.c.beta.messages.stream(**ask) as s:
                for t in s.text_stream:
                    if stop.is_set(): return
                    yield t
                if s.get_final_message().stop_reason == "refusal": raise RuntimeError("Claude declined to answer that")
        except self.sdk.AuthenticationError: raise RuntimeError("the Anthropic key was not accepted") from None
        except self.sdk.RateLimitError: raise RuntimeError("Anthropic rate limit reached, try again shortly") from None
        except self.sdk.APIStatusError as e:
            body = e.body if isinstance(e.body, dict) else {}
            raise RuntimeError((body.get("error") or {}).get("message") or f"HTTP {e.status_code}") from None
        except self.sdk.APIConnectionError: raise RuntimeError("could not reach Anthropic") from None


class ChatGPT:
    source, artist = "GPT", True
    """The user's own signed-in Codex CLI, run as `codex app-server`. This program never reads the login itself.
    Codex is a coding agent, so all its tools but image generation are switched off, along with plugins and MCP servers,
    it runs read-only in an empty directory, and any reply that still tries to use another tool is cut off.
    code_mode_host has to stay on for image generation. Its code runs without file or network access."""
    BUNDLED = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
    OFF = {"apps", "browser_use", "browser_use_external", "browser_use_full_cdp_access", "computer_use", "goals", "hooks",
           "in_app_browser", "in_app_local_automation", "memories", "multi_agent", "multi_agent_v2", "plugins", "plugin_sharing",
           "remote_plugin", "shell_snapshot", "shell_tool", "skill_mcp_dependency_install", "sleep_tool", "tool_suggest", "unified_exec",
           "unified_exec_tty", "view_image", "external_agent_memory_import", "workspace_dependencies"}
    MUST = {"shell_tool", "unified_exec", "plugins", "computer_use"}  # refuse to start if these cannot be switched off
    CHAT_ITEMS = {"userMessage", "agentMessage", "reasoning", "imageGeneration"}

    def __init__(self, a):
        self.codex = shutil.which("codex") or self.BUNDLED
        if not os.path.exists(self.codex): raise RuntimeError("Codex CLI not found")
        r = subprocess.run([self.codex, "login", "status"], capture_output=True, text=True)
        if "ChatGPT" not in r.stdout + r.stderr: raise RuntimeError("Codex is not signed in with ChatGPT. Run: codex login")
        self.env = {k: v for k, v in os.environ.items() if k not in KEYS}  # Codex has no use for the other services' keys
        self.p, self.thread, self.at = None, None, None
        self.dir = tempfile.mkdtemp(prefix="token-boy-")
        atexit.register(shutil.rmtree, self.dir, True)
        self.start()

    def start(self):
        known = {l.split()[0]: l for l in subprocess.run([self.codex, "features", "list"], capture_output=True, text=True, env=self.env).stdout.splitlines() if l.split()}
        if self.MUST - known.keys(): raise RuntimeError(f"This Codex version has no switch for {self.MUST - known.keys()}; not starting it as a chat backend")
        args = [self.codex, "app-server", "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0"]
        for f in sorted(self.OFF & known.keys()):
            if "removed" not in known[f]: args += ["--disable", f]
        for s in self.mcp_servers(): args += ["-c", f"mcp_servers.{s}.enabled=false"]
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=self.dir, env=self.env)
        self.q, self.n = queue.Queue(), 0
        threading.Thread(target=self.read, args=(self.p, self.q), daemon=True).start()
        self.call("initialize", {"clientInfo": {"name": "token_boy", "title": "token-boy", "version": "1.0"}})
        self.write({"method": "initialized"})
        self.thread = None

    def models(self):
        d = [m for m in self.call("model/list", {})["data"] if not m.get("hidden")]
        return [m["id"] for m in d]

    def mcp_servers(self):
        import tomllib
        try: cfg = tomllib.load(open(os.path.join(os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex")), "config.toml"), "rb"))
        except FileNotFoundError: return []
        return list(cfg.get("mcp_servers", {}))

    @staticmethod
    def read(p, q):
        for l in p.stdout:
            try: q.put(json.loads(l))
            except ValueError: pass
        q.put({"method": "bridge/exited"})

    def write(self, m): self.p.stdin.write(json.dumps(m) + "\n"); self.p.stdin.flush()
    def send(self, method, params): self.n += 1; self.write({"id": self.n, "method": method, "params": params}); return self.n
    def event(self, timeout=60):
        try: e = self.q.get(timeout=timeout)
        except queue.Empty: raise RuntimeError("Codex stopped responding") from None
        if e.get("method") == "bridge/exited": raise RuntimeError("Codex exited")
        if "id" in e and "method" in e:  # a server request: approvals and the like are always refused
            self.write({"id": e["id"], "error": {"code": -32601, "message": "not supported by this client"}})
        return e
    def call(self, method, params):
        i = self.send(method, params)
        while True:
            e = self.event()
            if e.get("id") == i and "method" not in e:
                if "error" in e: raise RuntimeError(e["error"].get("message", "Codex error"))
                return e["result"]

    def reply(self, model, history, text, stop):
        if self.p.poll() is not None: self.start()
        if not self.thread or self.at != (model, len(history)):  # new chat, or another model wrote part of it: start a thread and tell it the story so far
            r = self.call("thread/start", {"model": model, "cwd": self.dir, "sandbox": "read-only", "approvalPolicy": "never",
                                           "ephemeral": True, "baseInstructions": SYSTEM_TOOL})
            if r["sandbox"].get("type") != "readOnly": raise RuntimeError("Codex did not accept the read-only sandbox")
            self.thread = r["thread"]["id"]
            if history: text = "The conversation so far:\n" + "\n".join(f"{m['role']}: {m['content']}" for m in history[-20:]) + "\n\nThe user now says:\n" + text
        self.at = (model, len(history) + 2)
        turn = self.call("turn/start", {"threadId": self.thread, "effort": "low", "input": [{"type": "text", "text": text}]})["turn"]["id"]
        halted, last = None, time.time()
        while True:
            if stop.is_set() and not halted: halted = "stop"; self.send("turn/interrupt", {"threadId": self.thread, "turnId": turn})
            try: e = self.q.get(timeout=0.1)
            except queue.Empty:
                if time.time() - last > 180: raise RuntimeError("no answer from ChatGPT in 3 minutes") from None
                continue
            last = time.time(); self.q.queue.appendleft(e); e = self.event()
            m, p = e.get("method", ""), e.get("params", {})
            if m == "item/agentMessage/delta" and not halted: yield p["delta"]
            elif m == "item/started" and p["item"]["type"] == "imageGeneration": yield ("status", "drawing")
            elif m == "item/completed" and p["item"]["type"] == "imageGeneration" and not halted:
                i = p["item"]
                if i.get("failure"): raise RuntimeError("your plan's picture limit is used up for now")
                if i.get("result"): yield ("image", base64.b64decode(i["result"]))
                elif i.get("savedPath"): yield ("image", open(i["savedPath"], "rb").read())
                else: raise RuntimeError("the picture did not arrive")
            elif m == "item/started" and p["item"]["type"] not in self.CHAT_ITEMS and not halted:
                halted = f"blocked: the model tried to use a tool ({p['item']['type']})"
                self.send("turn/interrupt", {"threadId": self.thread, "turnId": turn})
            elif m == "turn/completed" and p["turn"]["id"] == turn:
                if halted and halted != "stop": raise RuntimeError(halted)
                if p["turn"].get("error"): raise RuntimeError(p["turn"]["error"].get("message", "turn failed"))
                return


class Chats:
    """Saved conversations, one JSON file each, readable only by this user. With no folder they last until the bridge stops."""
    SHOWN = 32  # the menu on the GBA holds this many
    NOTHING = "(no reply)"

    def __init__(self, folder): self.dir, self.mem = folder, {}
    def new(self): return {"id": time.strftime("%Y%m%d-%H%M%S-") + os.urandom(2).hex(), "updated": 0, "model": "", "messages": [], "pictures": []}
    def path(self, chat): return os.path.join(self.dir, chat["id"] + ".json")
    def save(self, chat):
        if all(m["content"] == self.NOTHING for m in chat["messages"] if m["role"] == "assistant"): return  # nothing was answered yet
        chat["updated"] = time.time()
        if not self.dir: self.mem[chat["id"]] = chat; return
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        tmp = self.path(chat) + ".tmp"
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f: json.dump(chat, f, indent=1)
        os.replace(tmp, self.path(chat))  # a crash leaves the old file or the new one, never half of one
    def delete(self, chat):
        self.mem.pop(chat["id"], None)
        if self.dir and os.path.exists(self.path(chat)): os.remove(self.path(chat))
    def recent(self):
        got = list(self.mem.values())
        for n in sorted(os.listdir(self.dir)) if self.dir and os.path.isdir(self.dir) else []:
            if not n.endswith(".json"): continue
            try:
                c = json.load(open(os.path.join(self.dir, n))); c["id"] = n[:-5]
                assert c["messages"] and all(m["role"] in ("user", "assistant") and isinstance(m["content"], str) for m in c["messages"])
                float(c["updated"]), c["model"], [(int(i), str(f)) for i, f in c["pictures"]]; got.append(c)
            except (OSError, ValueError, KeyError, TypeError, AssertionError): print(f"Skipping a saved chat that cannot be read: {n}")
        return sorted(got, key=lambda c: -c["updated"])[:self.SHOWN]
    @staticmethod
    def label(chat):
        t = " ".join(ascii_only(chat["messages"][0]["content"]).split()) or "(untitled)"
        when, now = time.localtime(chat["updated"]), time.localtime()
        day = "%H:%M" if when[:3] == now[:3] else "%b %d" if when[0] == now[0] else "%Y"
        return (t if len(t) < 20 else t[:17].rstrip() + "..") + "\t" + time.strftime(day, when)
    @classmethod
    def replay(cls, chat, picture=True, room=3300):
        """The end of a conversation as the bytes the GBA redraws it from. Its screen buffer holds 127 lines of 28."""
        out, ms = [], chat["messages"]; last = chat["pictures"][-1][0] if picture and chat["pictures"] else -1
        for i in range(len(ms) - 1, -1, -1):
            t, b = ms[i]["content"], b""
            for part in re.split(r"(\[you showed a picture(?:: .*?)?\])", t, flags=re.S) if ms[i]["role"] == "assistant" else [t]:
                if part.startswith("[you showed a picture"): b += bytes([SUB]) + (b"[picture: see the menu]" if i == last else b"[picture]")
                elif part.strip(): b += bytes([RS if ms[i]["role"] == "user" else FS]) + ascii_only(part.strip()).encode()
            cost = sum(28 + len(l) * 5 // 4 for l in b.split(b"\n"))  # word wrap wastes some of each line
            if out and cost > room: out.append(bytes([NAK]) + b"- earlier part not shown -"); break
            if cost > room: b = b[:1] + b"..." + b[-2000:]
            room -= cost; out.append(b)
        return b"".join(reversed(out))


class Router:
    """Every model from every backend in one list, sharing one conversation at a time."""
    STATE = os.path.join(ROOT, "build", "last-model")
    DRAW_WITH = "google/gemini-3.1-flash-image"

    def __init__(self, a):
        kinds = {"all": [ChatGPT, River, Claude, OpenRouter], "chatgpt": [ChatGPT], "river": [River], "anthropic": [Claude], "openrouter": [OpenRouter], "mock": [Mock]}.get(a.backend, [OpenAICompatible])
        made, why = [None] * len(kinds), []
        def make(i):
            try: b = kinds[i](a); made[i] = (b, b.models())
            except Exception as e: why.append(f"{kinds[i].__name__} is not available: {clean(e)}")
        ts = [threading.Thread(target=make, args=(i,)) for i in range(len(kinds))]
        for t in ts: t.start()
        for t in ts: t.join()
        for w in why: print(w)
        self.list = [(b, m) for x in made if x for b, m in [(x[0], m) for m in x[1]]][:90]
        if any(isinstance(b, Claude) for b, _ in self.list): self.list = [x for x in self.list if not x[1].startswith("anthropic/")]  # no need to offer them twice
        if not self.list: print("No hosted model is available. Set RIVER_API_KEY or ANTHROPIC_API_KEY, or sign in with: codex login"); sys.exit(3)
        self.openrouter = next((x[0] for x in made if x and isinstance(x[0], OpenRouter)), None)
        self.chatgpt = next((x[0] for x in made if x and isinstance(x[0], ChatGPT)), None)
        for b, _ in self.list: b.artist = bool(self.chatgpt or self.openrouter)
        self.remember = a.backend == "all" and not a.model
        self.chats, self.listed = Chats(None if a.no_save else a.chats or os.path.join(ROOT, *(("build", "mock-chats") if a.backend == "mock" else ("chats",)))), []
        self.reset()
        want = [a.model] if a.model else []
        if self.remember and os.path.exists(self.STATE): want.append(open(self.STATE).read().strip())
        want += ["gpt-6.2-sol", "moonshotai/Kimi-K3.1-Pro", "claude-opus-5-6", "anthropic/claude-haiku-5.5"]
        names = [m for _, m in self.list]
        if a.model and a.model not in names: sys.exit(f"No model called {a.model}. Available: {', '.join(names)}")
        self.now = next((names.index(w) for w in want if w in names), 0)
    @property
    def name(self): return self.short(self.list[self.now][1])
    @staticmethod
    def short(m): return re.sub(r"-FP8$|^NVIDIA-|-\d+B-A\d+B-NVFP4$", "", m.split("/")[-1]).replace("DeepSeek", "DS").replace("deepseek", "ds")
    def labels(self): return [ascii_only(self.short(m))[:21] + "\t" + b.source for b, m in self.list]
    def use(self, n):
        if 0 <= n < len(self.list):
            self.now = n
            os.makedirs(os.path.dirname(self.STATE), exist_ok=True)
            if self.remember: open(self.STATE, "w").write(self.list[n][1])
    def reset(self, chat=None):
        self.chat = chat or self.chats.new()
        if self.chatgpt: self.chatgpt.thread = None  # its thread belongs to the chat we are leaving
    def list_chats(self):
        self.listed = self.chats.recent()  # the GBA answers with a place in this list
        return [("*" if c["id"] == self.chat["id"] else " ") + self.chats.label(c) for c in self.listed]
    def open(self, n):
        """Switch to a saved chat, and to the model it last used if that is still on offer."""
        if not 0 <= n < len(self.listed): return False
        self.reset(self.listed[n]); names = [m for _, m in self.list]
        if self.chat["model"] in names: self.use(names.index(self.chat["model"]))
        return True
    def delete(self, n):
        if not 0 <= n < len(self.listed): return
        c = self.listed[n]; self.chats.delete(c)
        if c["id"] == self.chat["id"]: self.reset()
    def draw(self, prompt, stop):
        """For models that can only describe a picture: ChatGPT draws it if there is a plan, otherwise a Gemini image model."""
        yield ("status", "drawing")
        ask = "Make this picture: " + prompt
        gpts = [m for b, m in self.list if b is self.chatgpt]
        if self.chatgpt: it = self.chatgpt.reply("gpt-6.2-sol" if "gpt-6.2-sol" in gpts else gpts[0], [], ask, stop); self.chatgpt.thread = None
        elif not self.openrouter: raise RuntimeError("this model cannot draw, and neither ChatGPT nor OpenRouter is set up")
        else: it = self.openrouter.reply(self.DRAW_WITH, [], ask, stop)
        got = False
        for x in it:
            if isinstance(x, tuple): got |= x[0] == "image"; yield x
        if self.chatgpt: self.chatgpt.thread = None
        if not got and not stop.is_set(): raise RuntimeError("no picture came back")
    def reply(self, text, stop):
        backend, model = self.list[self.now]
        chat = self.chat; history = chat["messages"]  # held on to, so a reply that ends late still goes to its own chat
        said, held = "", ""
        try:
            for x in backend.reply(model, history, text, stop):
                if isinstance(x, tuple):
                    if x[0] == "image": said += "[you showed a picture]"
                    yield x; continue
                held += x
                while held:  # pass text on, but hold back anything that is or may become a <draw> tag
                    i = held.find("<")
                    if i < 0 or not ("<draw>".startswith(held[i:i + 6]) or held[i:].startswith("<draw>")): i = len(held) if i < 0 else i + 1
                    if i: said += held[:i]; yield held[:i]; held = held[i:]; continue
                    m = re.match(r"<draw>(.*?)</draw>", held, re.S)
                    if not m: break
                    held = held[m.end():]; said += f"[you showed a picture: {m[1]}]"
                    yield from self.draw(m[1], stop)
            if held.startswith("<draw>"): said += "[you showed a picture]"; yield from self.draw(held[6:], stop)
            elif held: said += held; yield held
        finally:
            history += [{"role": "user", "content": text}, {"role": "assistant", "content": said.strip() or Chats.NOTHING}]
            chat["model"] = model
            try: self.chats.save(chat)
            except OSError as e: print("  could not save this chat:", e)


class Session:
    def __init__(self, conn, model, log):
        self.c, self.m, self.log, self.lock = conn, model, log, threading.Lock()
        self.stop, self.job = threading.Event(), None
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def tx(self, b):
        with self.lock:
            try: self.c.sendall(b)
            except OSError: self.stop.set()
    def answer(self, text):
        done, chat = threading.Event(), self.m.chat
        def beat():
            while not done.wait(0.2): self.tx(bytes([SYN]))
        threading.Thread(target=beat, daemon=True).start()
        out, t0, first = "", time.time(), None
        try:
            for t in self.m.reply(text, self.stop):
                if self.stop.is_set(): continue
                if isinstance(t, tuple):
                    if t[0] == "status": self.tx(bytes([US]) + t[1].encode() + bytes([ETX]))
                    else:
                        d = os.path.join(ROOT, "out", "pictures"); os.makedirs(d, exist_ok=True)
                        f = os.path.join(d, time.strftime("%Y%m%d-%H%M%S.png")); open(f, "wb").write(t[1])
                        chat["pictures"].append([len(chat["messages"]) + 1, os.path.basename(f)])
                        self.tx(bytes([SO]) + gba_picture(t[1])); print(f"  picture saved to {f}, {time.time() - t0:.1f} s")
                    continue
                t = ascii_only(t if out else t.lstrip())
                if t and not self.stop.is_set(): first = first or time.time() - t0; out += t; self.tx(t.encode())
            end = b""
        except Exception as e:
            end = bytes([NAK]) + ascii_only(clean(e))[:160].encode(); print("  error:", clean(e))
        done.set()
        self.tx(end + bytes([EOT]))
        if self.log: print(f"< {out}\n  first text {first or 0:.1f} s, total {time.time() - t0:.1f} s{', stopped' if self.stop.is_set() else ''}")
    def show_chat(self):
        pic = b""
        for _, f in self.m.chat["pictures"][-1:]:
            try: pic = bytes([SO]) + gba_picture(open(os.path.join(ROOT, "out", "pictures", os.path.basename(f)), "rb").read())
            except (OSError, ValueError): pass  # the picture file is gone or damaged; the words are still here
        self.tx(Chats.replay(self.m.chat, bool(pic)) + pic + bytes([EOT]))
    def cancel(self):
        self.stop.set()
        if self.job: self.job.join(15)
        self.stop.clear()
    def run(self):
        self.m.reset(); buf, pick = b"", 0
        name = lambda: self.tx(bytes([SOH]) + ascii_only(self.m.name)[:17].encode() + bytes([ETX]))
        while True:
            try: d = self.c.recv(4096)
            except OSError: d = b""
            if not d: break
            for b in d:
                if pick:
                    self.cancel(); n = b - 32
                    if pick == DC2: self.m.use(n); name(); print("Model:", self.m.name)
                    elif pick == EM: self.m.delete(n)
                    elif self.m.open(n): name(); self.show_chat(); print(f"Opened a saved chat, {len(self.m.chat['messages']) // 2} turns, model: {self.m.name}")
                    else: name(); self.tx(bytes([NAK]) + b"- that chat is gone -" + bytes([EOT]))
                    pick = 0
                elif b == ENQ: name()
                elif b == DC1: self.tx(bytes([GS]) + "\n".join(("*" if i == self.m.now else " ") + l for i, l in enumerate(self.m.labels()[:32])).encode() + bytes([ETX]))
                elif b in (DC2, DC4, EM): pick = b
                elif b == DC3: self.cancel(); self.tx(bytes([GS]) + "\n".join(self.m.list_chats()).encode() + bytes([ETX]))
                elif b == FF: self.cancel(); self.m.reset(); buf = b""
                elif b == CAN: self.stop.set()
                elif b == ETX:
                    text, buf = buf.decode("ascii", "ignore").strip(), b""
                    self.cancel()
                    if self.log: print("> " + text)
                    self.job = threading.Thread(target=self.answer, args=(text,), daemon=True); self.job.start()
                elif 32 <= b < 127 and len(buf) < 600: buf += bytes([b])
        self.cancel(); print("GBA disconnected")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("all", "chatgpt", "river", "anthropic", "openrouter", "openai-compatible", "mock"), default="all")
    ap.add_argument("--model"), ap.add_argument("--base-url"), ap.add_argument("--port", type=int, default=5480)
    ap.add_argument("--quiet", action="store_true", help="do not print the conversation")
    ap.add_argument("--no-save", action="store_true", help="forget chats when the bridge stops")
    ap.add_argument("--chats", metavar="DIR", help="where chats are saved (default: chats/ in this folder)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so the temporary directory is removed
    load_keys(); model = Router(a)
    print(f"Chats are saved in {model.chats.dir}" if model.chats.dir else "Chats are not saved")
    s = socket.create_server(("127.0.0.1", a.port))  # this Mac only
    print(f"{len(model.list)} models, using {model.name}. Waiting for the GBA on 127.0.0.1:{a.port}", flush=True)
    while True:
        conn, _ = s.accept(); print("GBA connected", flush=True)
        Session(conn, model, not a.quiet).run()


if __name__ == "__main__":
    try: sys.stdout.reconfigure(line_buffering=True); main()
    except KeyboardInterrupt: pass
