"""Compare Gemma 4 12B named checkpoint forks with uncached greedy requests.

Run against a dedicated loom-serve supporting gemma4_replay_stride and logprobs:
    python gemma4_replay.py http://127.0.0.1:8080 --model google/gemma-4-12B-it

Use the Gemma 4 reference kit, Q4_K_M, --draft none --logprobs. In the active
chat preset's execution object set checkpoint_capacity=4, prefix_cache_capacity=0
and gemma4_replay_stride=2 (this kit advances source position twice per token).
This diagnostic compares the reported chosen-token log probabilities exactly.
It requires stable repeats on each path. A score difference exits 1 after all
pairs have been measured. Only the chosen-token scores are compared.
"""

import argparse
import json
import math
import uuid
from urllib.request import Request, urlopen


def trace(reply):
    choice = reply["choices"][0]
    text = choice["message"]["content"]
    rows = (choice.get("logprobs") or {}).get("content")
    if not text or not rows:
        raise ValueError("missing answer or token scores: check --logprobs and loom-serve")
    scores = [(row["token"], row["logprob"]) for row in rows]
    if not all(math.isfinite(value) for _, value in scores):
        raise ValueError("non-finite log probability")
    usage = reply["usage"]
    if len(scores) != usage["completion_tokens"]:
        raise ValueError("incomplete token scores")
    return text, choice["finish_reason"], usage["prompt_tokens"], usage["completion_tokens"], scores


def compare(fresh, fork, position):
    for reply, expected in ((fresh, 0), (fork, position)):
        cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        if cached != expected or position <= 0:
            raise ValueError(f"expected {expected} cached tokens, got {cached} at position {position}")
    a, b = trace(fresh), trace(fork)
    if a[:-1] != b[:-1] or len(a[-1]) != len(b[-1]):
        raise ValueError(f"answer, finish, counts or score lengths differ: {a[:-1]} vs {b[:-1]}")
    deltas = []
    for i, (left, right) in enumerate(zip(a[-1], b[-1])):
        if left[0] != right[0]:
            raise ValueError(f"token {i} differs at checkpoint {position}: {left} vs {right}")
        deltas.append(abs(left[1] - right[1]))
    return {"scores": len(deltas), "changed": sum(d != 0 for d in deltas),
            "max_abs": max(deltas), "index": deltas.index(max(deltas))}


def measure(ask, messages, key, position):
    fresh, fork = ask(messages), ask(messages, key)
    result = compare(fresh, fork, position)
    control, repeat = ask(messages), ask(messages, key)
    compare(control, repeat, position)
    if trace(fresh) != trace(control) or trace(fork) != trace(repeat):
        raise ValueError("unstable repeat within a path")
    return result


def run(url, model):
    def call(method, path, session, body=None, pin=None):
        headers = {"Content-Type": "application/json", "X-Loom-Model": model, "X-Loom-Session": session}
        if pin:
            headers["X-Loom-Checkpoint"] = pin
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url.rstrip("/") + path, data, headers, method=method), timeout=180) as response:
            return json.load(response)

    def ask(messages, pin=None):
        return call("POST", "/v1/chat/completions", uuid.uuid4().hex,
                    dict(model=model, messages=messages, temperature=0, max_tokens=64,
                         enable_thinking=False, logprobs=True), pin)

    tails = set()
    changed = 0
    for i in range(4):
        key = uuid.uuid4().hex
        path = "/v1/checkpoints/" + key
        prompt = "Remember the code COBALT." + " More" * i + " Reply with only READY."
        history = [{"role": "user", "content": prompt}]
        root = call("POST", "/v1/chat/completions", key,
                    dict(model=model, messages=history, temperature=0, max_tokens=64, enable_thinking=False))
        answer = root["choices"][0]
        if answer["finish_reason"] != "stop" or answer["message"]["content"].strip() != "READY":
            raise ValueError(f"unexpected root: {answer}")
        history.append({"role": "assistant", "content": answer["message"]["content"]})
        # The generation prompt ends with a four-token empty thought channel.
        end = root["usage"]["prompt_tokens"] - 4
        tails.add(end % 4)
        receipt = call("POST", path, key)
        try:
            position = receipt["position"]
            if position != end - end % 4:
                raise ValueError(f"wrong replay boundary: {position} for prefix {end}")
            for question in ("What was the code?", "List the numbers from one to ten, separated by commas."):
                messages = history + [{"role": "user", "content": question}]
                result = measure(ask, messages, key, position)
                changed += result["changed"]
                print(json.dumps(dict(tail=end % 4, cached=position, question=question, **result)))
        finally:
            call("DELETE", path, key)
    if tails != set(range(4)):
        raise ValueError(f"incomplete alignment coverage: {tails}")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    if run(args.url, args.model):
        raise SystemExit("checkpoint and fresh token scores differ")
