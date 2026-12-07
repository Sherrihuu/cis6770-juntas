"""Query access to f: the LLM (through Ollama) and the synthetic functions."""

import hashlib
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from .prompts import render_prompt, stable_seed

URL = "http://127.0.0.1:11434"
OPTIONS = {"temperature": 0.0, "num_predict": 32, "num_ctx": 4096, "seed": 6770, "top_p": 1.0, "top_k": 40}
MISSING = -30.0     # log-probability of a token outside the top 10 (never happened in our runs)


class Oracle:
    def __init__(self, spec):
        self.spec = spec
        self.calls = 0
        self.seen = set()

    def __call__(self, x):
        x = tuple(x)
        self.calls += 1
        self.seen.add(x)
        return self.answer(x)


class Synthetic(Oracle):
    """Clean by default. Set leak to a distractor, or flip_rate > 0, for the other two kinds."""

    def __init__(self, spec, leak=None, flip_rate=0.0):
        super().__init__(spec)
        self.leak, self.flip_rate = leak, flip_rate

    def answer(self, x):
        y = self.spec.rule(x)
        if self.flip_rate and stable_seed("flip", self.spec.function_id, x) / 2**64 < self.flip_rate:
            y = 1 - y
        if self.leak is not None and x[self.leak] and self.spec.k(x) == 2:
            y = 1 - y
        return y


def ask(model, prompt, logprobs):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "keep_alive": "5m", "options": OPTIONS}
    if logprobs:
        body.update(logprobs=True, top_logprobs=10)
    request = Request(URL + "/api/chat", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    # no proxy, since Ollama runs locally
    with build_opener(ProxyHandler({})).open(request, timeout=120) as response:
        return json.loads(response.read())


def parse(reply):
    text = reply["message"]["content"]
    label = int(text) if text.strip() in ("0", "1") else None
    lp = {"0": MISSING, "1": MISSING}
    if reply.get("logprobs"):
        for token in reply["logprobs"][0]["top_logprobs"]:
            t = token["token"].strip()
            if t in lp:
                lp[t] = max(lp[t], token["logprob"])
    return text, label, lp["0"], lp["1"]


class Gemma(Oracle):
    """Every answer is saved in a .jsonl file, and a saved prompt is never sent again."""

    logprobs = False

    def __init__(self, spec, cache, model="gemma3:4b", render=render_prompt):
        super().__init__(spec)
        self.model, self.render = model, render
        self.path = Path(cache)
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                self.store(json.loads(line))

    def store(self, row):
        # an answer other than 0 or 1 counts as 0
        self.cache[row["key"]] = (row["label"] or 0, row.get("lp0"), row.get("lp1"))

    def key(self, prompt):
        return sha256({"options": {**OPTIONS, "model": self.model}, "prompt": prompt})

    def query(self, x):
        """Returns the answer and the log-probabilities of 0 and 1."""
        prompt = self.render(self.spec, x)
        key = self.key(prompt)
        if key not in self.cache:
            text, label, lp0, lp1 = parse(ask(self.model, prompt, self.logprobs))
            row = {"key": key, "model": self.model, "function_id": self.spec.function_id, "n": self.spec.n,
                   "bits": "".join(map(str, x)), "label": label, "raw_text": text}
            if self.logprobs:
                row.update(lp0=lp0, lp1=lp1)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
            self.store(row)
        return self.cache[key]

    def answer(self, x):
        return self.query(x)[0]


class GemmaLogprobs(Gemma):
    logprobs = True

    def key(self, prompt):
        return sha256({"model": self.model, "options": OPTIONS, "logprobs": self.logprobs, "prompt": prompt})

    def margin(self, x):
        y, lp0, lp1 = self.query(x)
        return y, lp1 - lp0


class GemmaSecond(GemmaLogprobs):
    """The runs on the second machine in section 7.2, which did not save log-probabilities."""
    logprobs = False


def sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
