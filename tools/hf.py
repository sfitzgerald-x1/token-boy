"""Load a Hugging Face Llama checkpoint and byte-level BPE tokenizer without torch or transformers."""
import json, re, struct
import numpy as np


class HFCheckpoint:
    shared = True

    def __init__(self, d, seq=512):
        c = json.load(open(f"{d}/config.json"))
        assert c["model_type"] == "llama" and c["tie_word_embeddings"] and not c["attention_bias"]
        assert c["rope_parameters"]["rope_theta"] == 10000
        self.dim, self.hidden, self.layers = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
        self.heads, self.kv_heads, self.vocab = c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"]
        self.hd, self.seq = c["head_dim"], seq
        raw = np.memmap(f"{d}/model.safetensors", "u1", "r")
        n = struct.unpack("<Q", raw[:8].tobytes())[0]
        h = json.loads(raw[8:8 + n].tobytes())

        def get(name):
            t = h[name]; a, b = t["data_offsets"]
            assert t["dtype"] == "BF16"
            u = np.frombuffer(raw[8 + n + a:8 + n + b].tobytes(), "<u2").astype("<u4") << 16
            return u.view("<f4").reshape(t["shape"])

        def stack(s): return [get(f"model.layers.{l}.{s}.weight") for l in range(self.layers)]
        # HF stores rotary pairs split in halves; the engine wants them interleaved
        def unperm(w, heads): return w.reshape(heads, 2, self.hd // 2, -1).swapaxes(1, 2).reshape(w.shape)
        self.emb = self.out = get("model.embed_tokens.weight")
        self.rms_att, self.rms_ffn = stack("input_layernorm"), stack("post_attention_layernorm")
        self.wq = [unperm(w, self.heads) for w in stack("self_attn.q_proj")]
        self.wk = [unperm(w, self.kv_heads) for w in stack("self_attn.k_proj")]
        self.wv, self.wo = stack("self_attn.v_proj"), stack("self_attn.o_proj")
        self.w1, self.w2, self.w3 = stack("mlp.gate_proj"), stack("mlp.down_proj"), stack("mlp.up_proj")
        self.rms_final = get("model.norm.weight")


class BPE:
    """GPT-2 style byte-level BPE."""
    SPLIT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

    def __init__(self, d):
        t = json.load(open(f"{d}/tokenizer.json"))
        v = t["model"]["vocab"]
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
        self.b2u = {b: chr(b) for b in keep}
        for i, b in enumerate(b for b in range(256) if b not in keep): self.b2u[b] = chr(256 + i)
        u2b = {u: b for b, u in self.b2u.items()}
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.vocab, self.rank = v, {tuple(m): i for i, m in enumerate(t["model"]["merges"])}
        self.toks = [b""] * len(v)
        for s, i in v.items(): self.toks[i] = s.encode() if s in self.special or any(c not in u2b for c in s) else bytes(u2b[c] for c in s)
        # convert.py ranks merges by score
        self.scores = [-1e9] * len(v)
        for (a, b), r in self.rank.items(): self.scores[v[a + b]] = max(self.scores[v[a + b]], -r)

    def encode(self, text, bos=False):
        out = []
        for w in self.SPLIT.findall(text):
            p = [self.b2u[b] for b in w.encode()]
            while len(p) > 1:
                r, i = min((self.rank.get((p[i], p[i + 1]), 1 << 30), i) for i in range(len(p) - 1))
                if r == 1 << 30: break
                p[i:i + 2] = [p[i] + p[i + 1]]
            out += [self.vocab[s] for s in p]
        return out

    def decode(self, ids): return b"".join(self.toks[i] for i in ids).decode("utf-8", "replace")


PRE = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n"
POST = "\n\n### Response:\n"
def prompt(q): return PRE + q + POST
