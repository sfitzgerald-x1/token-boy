"""Checks on how the bridge treats keys, and on the Claude backend against a stand-in for the SDK. No network. usage: test_bridge.py"""
import argparse, contextlib, http.server, io, os, sys, tempfile, threading, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge as B
FAKE = "not-a-real-" + "key-0123456789"


def test_env_file():
    with tempfile.TemporaryDirectory() as d:
        open(d + "/.env", "w").write(f"export RIVER_API_KEY='{FAKE}' # note\nOTHER_SECRET=leave-me\nLLM_API_KEY=$(touch {d}/ran)\n")
        old = dict(os.environ); os.environ["HOME"] = d
        try: B.load_keys(); assert os.environ["RIVER_API_KEY"] == FAKE; assert "OTHER_SECRET" not in os.environ; assert not os.path.exists(d + "/ran")
        finally: os.environ.clear(); os.environ.update(old)


def test_errors_hide_keys():
    os.environ["RIVER_API_KEY"] = FAKE
    s = B.clean(f"bad key {FAKE}; Incorrect API key provided: sk-" + "ab12****wxyz.")
    assert FAKE not in s and "wxyz" not in s, s
    del os.environ["RIVER_API_KEY"]


def test_key_not_sent_on_redirect():
    seen = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(302); self.send_header("Location", f"http://127.0.0.1:{s.server_port}/elsewhere"); self.end_headers()
        def log_message(self, *a): pass
    s = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
    os.environ["LLM_API_KEY"] = FAKE
    b = B.OpenAICompatible(argparse.Namespace(base_url=f"http://127.0.0.1:{s.server_port}", model="m"))
    try: b.open("/models", None, 5); raise AssertionError("followed the redirect")
    except RuntimeError as e: assert "302" in str(e)
    finally: del os.environ["LLM_API_KEY"]; s.shutdown()
    assert [p for p, _ in seen] == ["/models"], seen


def fake_sdk(calls, stop_reason="end_turn"):
    m = types.ModuleType("anthropic")
    class AnthropicError(Exception): pass
    class APIError(AnthropicError): pass
    class APIStatusError(APIError): pass
    class APIConnectionError(APIError): pass
    class AuthenticationError(APIStatusError): pass
    class RateLimitError(APIStatusError): pass
    m.__dict__.update({k: v for k, v in locals().items() if isinstance(v, type)})
    N = types.SimpleNamespace
    def model(i, t, low): return N(id=i, created_at=t, capabilities=N(effort=N(low=N(supported=low))))
    class Stream:
        text_stream = ["Hel", "lo"]
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return N(stop_reason=stop_reason)
    class Anthropic:
        def __init__(self, **k):
            self.models = N(list=lambda: [model("claude-opus-5-5", 1, True), model("claude-haiku-5-5", 3, True), model("claude-opus-5-6", 5, True), model("claude-sonnet-5-6", 4, True)])
            self.beta = N(messages=N(stream=lambda **k: calls.append(k) or Stream()))
        def with_options(self, **k): return self
    m.Anthropic = Anthropic
    return m


def test_claude():
    calls = []; sys.modules["anthropic"] = fake_sdk(calls)
    c = B.Claude(None)
    assert c.models() == ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]
    h = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert "".join(c.reply("claude-opus-5-6", h, "hi", threading.Event())) == "Hello"
    k = calls[-1]; assert k["fallbacks"] == "default" and k["output_config"] == {"effort": "low"} and k["messages"][-1] == {"role": "user", "content": "hi"} and len(k["messages"]) == 3
    list(c.reply("claude-haiku-5-5", [], "hi", threading.Event())); assert "fallbacks" not in calls[-1]
    sys.modules["anthropic"] = fake_sdk(calls, "refusal"); c = B.Claude(None); c.models()
    try: list(c.reply("claude-opus-5-6", [], "hi", threading.Event())); raise AssertionError("refusal was not reported")
    except RuntimeError as e: assert "declined" in str(e)


def test_nothing_set_up():
    kinds = {n: getattr(B, n) for n in ("ChatGPT", "River", "Claude", "OpenRouter")}
    class No:
        def __init__(self, a): raise RuntimeError("not set up")
    out = io.StringIO()
    try:
        for n in kinds: setattr(B, n, type(n, (No,), {}))
        with contextlib.redirect_stdout(out): B.Router(argparse.Namespace(backend="all", model=None))
        raise AssertionError("started with no models")
    except SystemExit as e: assert e.code == 3
    finally: [setattr(B, n, k) for n, k in kinds.items()]


def test_chats_stay_apart():
    r = B.Router(argparse.Namespace(backend="mock", model=None, chats=None, no_save=True)); stop = threading.Event()
    r.chatgpt = types.SimpleNamespace(thread="t"); say = lambda t: "".join(x for x in r.reply(t, stop))
    say("one"); first = r.chat; late = r.reply("late", stop); next(late)
    r.reset(); assert r.chatgpt.thread is None                      # the ChatGPT thread never carries over
    list(late); assert not r.chat["messages"] and [m["content"] for m in first["messages"]][2] == "late"   # a reply that ends after the switch
    say("two"); r.chatgpt.thread = "t"; assert [l[0] for l in r.list_chats()] == ["*", " "]
    assert r.open(1) and r.chat is first and r.chatgpt.thread is None and not r.open(9)
    r.list_chats(); r.delete(1); assert len(r.list_chats()) == 1 and r.chat["messages"] == []


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok ", n)
