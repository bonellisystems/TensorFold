#!/usr/bin/env python3
"""The stream climb M5-LANES.md's tables are measured with (standard library only).

N requests at once to one server: request i's prompt is "Variant {i}. " + one code prompt, 512 tokens each,
temperature 0, thinking off. Prints total completion tokens / wall seconds for each stream count.

  m5_stream_climb.py [--url http://127.0.0.1:8895/v1/chat/completions] [--model NAME] [--levels 16,32,64]
"""
import argparse, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT = ("Write a complete, well-commented Python module implementing a thread-safe "
          "LRU cache with TTL expiry, including a small CLI demo and unit tests using unittest.")


def one(url, model, i, max_tokens, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": f"Variant {i}. {PROMPT}"}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    tokens = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            for raw in res:
                line = raw.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                usage = json.loads(line[5:]).get("usage")
                if usage:
                    tokens = int(usage.get("completion_tokens") or 0)
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"
    return tokens, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8895/v1/chat/completions")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash")
    p.add_argument("--levels", default="16,32,64")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args()
    for n in [int(x) for x in a.levels.split(",")]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as pool:
            rows = list(pool.map(lambda i: one(a.url, a.model, i, a.max_tokens, a.timeout), range(n)))
        wall = time.perf_counter() - t0
        tokens = sum(t for t, _ in rows)
        failed = [e for _, e in rows if e]
        print(f"{n} streams: {tokens} tokens in {wall:.1f} s = {tokens / wall:.1f} tok/s"
              + (f", {len(failed)} failed ({failed[0]})" if failed else ""), flush=True)


if __name__ == "__main__":
    main()
