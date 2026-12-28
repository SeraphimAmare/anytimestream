import json, os, sys, time
import torch
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")]
from transformers import AutoModelForCausalLM, AutoTokenizer
from qwen import KV, PairOracle, Qwen


def load(name, bits):
    tok = AutoTokenizer.from_pretrained(name)
    hf = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
    net = Qwen(hf, bits=bits)
    del hf
    return tok, net


def chat(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s).input_ids


def prompts(tok, kind, n):
    from datasets import load_dataset
    if kind == "gsm8k":
        d = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
        return [(chat(tok, r["question"] + "\nReason step by step and end with 'The answer is <number>'."),
                 r["answer"].split("####")[1].strip().replace(",", "")) for r in d]
    d = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    return [(chat(tok, r["prompt"][0]), r["category"]) for r in d][:n]


def save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path, "w"))


@torch.inference_mode()
def generate(net, p, n, eos, which="full", mix=None, noise=None, temp=None):
    kv, out = KV(net, len(p) + n + 1), []
    lg = net.forward(p, kv, which, mix, last_only=True)[-1]
    while True:
        y = int((lg.float() / temp + noise[len(out)]).argmax()) if noise is not None else int(lg.argmax())
        out.append(y)
        if len(out) == n or y == eos:
            return out
        lg = net.extend(p + out, kv, len(p) + len(out) - 1, which, mix, last_only=True)[-1]
