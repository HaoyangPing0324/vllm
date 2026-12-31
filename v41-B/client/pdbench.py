"""Reproducible, dependency-free PD benchmark. Only targets an existing HTTP endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
from http.client import HTTPConnection, HTTPSConnection
import json
import math
import os
from pathlib import Path
import random
from statistics import median, mean
import sys
import threading
import time
from urllib.parse import urlsplit


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(cfg, index):
    # Independent deterministic token sequences. Warm-ups have negative IDs.
    random_ids = random.Random(f"{cfg.seed}:{cfg.input}:{index}")
    inputs = [random_ids.randrange(1024, 32000) for _ in range(cfg.input)]
    body = dict(model=cfg.model, prompt=inputs, max_tokens=cfg.output, temperature=0,
                stream=True, ignore_eos=True, stream_options={"include_usage": True})
    if cfg.mode == "ids":
        body["return_token_ids"] = True
    payload = encode(body)
    return index, payload, digest(payload)


def collect(cfg, request):
    index, payload, checksum = request
    url = urlsplit(cfg.url)
    http = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = http(url.hostname, url.port, timeout=cfg.timeout)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key := os.getenv("PD_BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    events = []
    row = dict(index=index, sha256=checksum, events=events)
    t0 = row["start_ns"] = time.perf_counter_ns()
    try:
        conn.request("POST", url.path, payload, headers)
        res = conn.getresponse()
        row["status"] = res.status
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status} {res.read(4096)!r}")
        if res.getheader("Content-Type", "").split(";")[0] != "text/event-stream":
            raise ValueError(f"not SSE: {res.read(4096)!r}")
        lines = []
        while True:
            line = res.readline()
            now = time.perf_counter_ns()
            if now - t0 > cfg.timeout * 1e9:
                raise TimeoutError("SSE exceeded time budget")
            if line.startswith(b"data:"):
                lines.append(line[5:].lstrip(b" ").rstrip(b"\r\n"))
            elif lines and not line.strip():
                data = b"\n".join(lines)
                lines.clear()
                events.append((now - t0, data))
                if data.strip() == b"[DONE]":
                    break
            if not line:
                raise EOFError("stream ended without [DONE]")
    except Exception as exc:
        row["error"] = repr(exc)
    finally:
        row["end_ns"] = time.perf_counter_ns()
        conn.close()
    return row


def decode(cfg, row, payload):
    """Decode after the measured phase, so the GIL does not skew arrivals."""
    row["events"] = [(dt, data.decode("utf-8", "replace")) for dt, data in row["events"]]
    if "error" in row:
        return
    usage = {}
    chunks, ids, text = [], [], []
    finish = None
    for ns, data in row["events"][:-1]:
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(event["error"])
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("unexpected completion index")
            if choice.get("prompt_token_ids") and choice["prompt_token_ids"] != json.loads(payload)["prompt"]:
                raise ValueError("server prompt IDs differ")
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            text.append(choice.get("text") or "")
            delta = choice.get("token_ids") or []
            if not all(type(t) is int and t >= 0 for t in delta):
                raise ValueError("invalid output IDs")
            ids.extend(delta)
            if (delta if cfg.mode == "ids" else text[-1]):
                chunks.append((ns / 1e6, len(delta)))
    if finish != "length":
        raise ValueError(f"unexpected finish reason: {finish!r}")
    if usage.get("prompt_tokens") != cfg.input or usage.get("completion_tokens") != cfg.output:
        raise ValueError(f"usage mismatch: {usage}")
    if cfg.mode == "ids" and len(ids) != cfg.output:
        raise ValueError(f"expected {cfg.output} streamed token IDs, got {len(ids)}")
    if not chunks:
        raise ValueError("no content")
    first = chunks[0][0]
    last = chunks[-1][0]
    gap = None
    if cfg.mode == "ids" and len(chunks) > 1 and chunks[0][1] == chunks[1][1] == 1:
        gap = chunks[1][0] - first
    row.update(text="".join(text), ids=ids, finish=finish, event_count=len(chunks),
               e2e_ms=row["events"][-1][0] / 1e6, token12_ms=gap,
               request_tps=cfg.output * 1e9 / row["events"][-1][0])
    if cfg.mode == "ids":
        # TTFT and TPOT require both endpoint token arrival boundaries.
        row["ttft_ms"] = first if chunks[0][1] == 1 else None
        row["tpot_ms"] = ((last - first) / (cfg.output - 1)
                          if cfg.output > 1 and chunks[0][1] == 1 and len(chunks) > 1 else None)
    else:
        row["first_text_ms"] = first
        row["text_tpot_proxy_ms"] = ((last - first) / (cfg.output - 1)
                                     if len(chunks) > 1 and cfg.output > 1 else None)


def phase(cfg, requests, concurrency, file):
    # Closed loop. One fresh HTTP connection per request. Include connect time.
    gate = threading.Barrier(concurrency, timeout=30)
    def worker(i):
        if i < concurrency:
            gate.wait()
        return collect(cfg, requests[i])
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(worker, range(len(requests))))
    elapsed = (max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows)) / 1e9
    with gzip.open(file, "xb", compresslevel=2) as raw:
        for req, row in zip(requests, rows, strict=True):
            try:
                decode(cfg, row, req[1])
            except Exception as exc:
                row["error"] = repr(exc)
            raw.write(encode(row) + b"\n")
    valid = [r for r in rows if "error" not in r]
    results = dict(requests=len(rows), errors=len(rows) - len(valid), seconds=elapsed,
                   requests_s=len(valid) / elapsed, output_tps=len(valid) * cfg.output / elapsed,
                   total_tps=len(valid) * (cfg.input + cfg.output) / elapsed)
    for name in ("ttft_ms", "token12_ms", "tpot_ms", "e2e_ms", "request_tps",
                 "first_text_ms", "text_tpot_proxy_ms"):
        data = sorted(r[name] for r in valid if r.get(name) is not None)
        if not data:
            continue
        results[name] = dict(n=len(data), mean=mean(data),
                             **{f"p{p}": data[math.ceil(p * len(data) / 100) - 1] for p in (50, 95, 99)})
    return results


def run(cfg):
    url = urlsplit(cfg.url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("expected full HTTP URL without credentials or query string")
    if min([cfg.input, cfg.output, cfg.requests, cfg.timeout, *cfg.concurrency]) < 1:
        raise ValueError("invalid workload")
    if max(cfg.concurrency) > cfg.requests or len(set(cfg.concurrency)) != len(cfg.concurrency):
        raise ValueError("use distinct concurrency levels at most equal to the request count")
    cfg.out.mkdir(parents=True, exist_ok=False)
    requests = [prepare(cfg, i) for i in range(-cfg.warmup, cfg.requests)]
    with gzip.open(cfg.out / "requests.jsonl.gz", "xb", compresslevel=2) as raw:
        for _, body, _ in requests:
            raw.write(body + b"\n")
    meta = dict(vars(cfg), out=str(cfg.out), corpus=digest(encode([x[-1] for x in requests])),
                client=digest(Path(__file__).read_bytes()), started=datetime.now(timezone.utc).isoformat(),
                python=sys.version, results={})
    def save():
        (cfg.out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    save()
    if cfg.warmup:
        meta["warmup_result"] = phase(cfg, requests[:cfg.warmup], 1, cfg.out / "warmup.jsonl.gz")
        save()
        if meta["warmup_result"]["errors"]:
            raise RuntimeError("warm-up failed; check warmup.jsonl.gz")
    for concurrency in cfg.concurrency:
        result = phase(cfg, requests[cfg.warmup:], concurrency, cfg.out / f"c{concurrency}.jsonl.gz")
        meta["results"][str(concurrency)] = result
        save()
        print(json.dumps({concurrency: result}), flush=True)
        if result["errors"]:
            raise RuntimeError(f"errors at concurrency {concurrency}; check raw records")


def compare(cfg):
    # Each pair represents exactly one workload and one round: compare A1 B1 A2 B2 ...
    if len(cfg.dirs) % 2:
        raise ValueError("provide pairs of baseline and candidate directories")
    pairs, groups = [], {}
    seen = set()
    for a, b in zip(cfg.dirs[::2], cfg.dirs[1::2]):
        base, cand = [json.loads((d / "summary.json").read_text()) for d in (a, b)]
        for field in ("client", "model", "input", "output", "corpus", "requests", "mode", "round", "concurrency"):
            if base[field] != cand[field]:
                raise ValueError(f"pair mismatch {a} {b}: {field}")
        for c in base["concurrency"]:
            ar, br = base["results"][str(c)], cand["results"][str(c)]
            if ar["errors"] or br["errors"]:
                raise ValueError(f"refusing incomplete pair {a} {b} c{c}")
            key = (base["label"], cand["label"], base["input"], base["output"], c, base["mode"])
            if (key, base["round"]) in seen:
                raise ValueError("duplicate benchmark round")
            seen.add((key, base["round"]))
            misses = []
            with gzip.open(a / f"c{c}.jsonl.gz") as x, gzip.open(b / f"c{c}.jsonl.gz") as y:
                count = 0
                for i, (l, r) in enumerate(zip(x, y, strict=True)):
                    left, right = json.loads(l), json.loads(r)
                    if left["sha256"] != right["sha256"] or i != left["index"] or i != right["index"]:
                        raise ValueError("request mismatch")
                    if left["text"] != right["text"] or left["ids"] != right["ids"]:
                        first_diff = next((j for j, (m, n) in enumerate(zip(left["ids"], right["ids"])) if m != n), None)
                        misses.append(dict(index=i, first_token_diff=first_diff, text_diff=left["text"] != right["text"]))
                    count += 1
                if count != base["requests"]:
                    raise ValueError("missing responses")
            delta = {}
            for name in ("output_tps", "total_tps", "requests_s", "ttft_ms", "tpot_ms", "token12_ms", "e2e_ms", "first_text_ms", "text_tpot_proxy_ms"):
                if name not in ar or name not in br:
                    continue
                if isinstance(ar[name], dict):
                    if ar[name]["n"] != count or br[name]["n"] != count:
                        continue
                    for k in ("mean", "p50", "p95", "p99"):
                        if ar[name][k]:
                            delta[f"{name}.{k}"] = (br[name][k] / ar[name][k] - 1) * 100
                elif ar[name]:
                    delta[name] = (br[name] / ar[name] - 1) * 100
            pairs.append(dict(group=key, round=base["round"], baseline=str(a), candidate=str(b),
                              matches=count-len(misses), mismatches=misses, percent_change=delta))
            groups.setdefault(key, []).append(delta)
    medians = []
    for group, rounds in groups.items():
        stats = {k: median(d[k] for d in rounds) for k in sorted(set.intersection(*(set(d) for d in rounds)))}
        medians.append(dict(group=group, rounds=len(rounds), median_percent_change=stats))
    print(json.dumps(dict(pairs=pairs, grouped=medians), indent=2))
    if any(p["mismatches"] for p in pairs):
        sys.exit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--url", required=True)
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--input", type=int, default=2048)
    p.add_argument("--output", type=int, default=64)
    p.add_argument("--requests", type=int, default=128)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--warmup", type=int, choices=range(0, 17), default=2)
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16, 32])
    p.add_argument("--seed", type=int, default=1230)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--mode", choices=["ids", "text"], default="ids")
    p.add_argument("--label", required=True)
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("compare").add_argument("dirs", nargs="+", type=Path)
    args = cli.parse_args()
    (run if args.command == "run" else compare)(args)
