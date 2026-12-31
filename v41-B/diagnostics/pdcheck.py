"""Small, local-only, vLLM TP4+TP4 handoff and prompt scoring checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import random
import re
import time


def require(test, message):
    if not test:
        raise ValueError(message)


def fetch(port, path, payload=None):
    # No environment proxies, automatic redirects, retries or credential forwarding.
    conn = HTTPConnection("127.0.0.1", port, timeout=240 if payload else 5)
    try:
        if payload:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        else:
            conn.request("GET", path)
        response = conn.getresponse()
        data = response.read(8 * 1024 * 1024 + 1)
        require(response.status == 200 and len(data) <= 8 * 1024 * 1024,
                f"HTTP {response.status} or oversized response at port {port}")
        return data
    finally:
        conn.close()


def counters(port):
    sources = {}
    requests = 0
    moon = {"bytes_transferred_sum": 0, "bytes_transferred_count": 0,
            "num_failed_transfers_total": 0, "num_failed_recvs_total": 0,
            "num_kv_expired_reqs_total": 0}
    for line in fetch(port, "/metrics").decode().splitlines():
        if line.startswith("vllm:prompt_tokens_by_source_total{"):
            key = re.search(r'source="([^"]+)"', line).group(1)
            sources[key] = sources.get(key, 0) + int(float(line.split("} ")[1].split()[0]))
        if line.startswith("vllm:request_success_total{"):
            requests += int(float(line.split("} ")[1].split()[0]))
        if line.startswith("vllm:mooncake_"):
            key = line.split("{")[0].removeprefix("vllm:mooncake_")
            if key in moon:
                moon[key] += int(float(line.split("} ")[1].split()[0]))
    require({"external_kv_transfer", "local_compute", "local_cache_hit"} <= sources.keys(),
            f"missing prompt counters on port {port}")
    return dict(sources, finished=requests, **moon)


def snapshot():
    return {"P": counters(17801), "D": counters(17802)}


def make_body(length, output, scored):
    rng = random.Random(f"v41-rs178-{length}")
    body = dict(model="deepseek-v41", prompt=[rng.randrange(1024, 32000) for _ in range(length)],
                max_tokens=output, ignore_eos=True, temperature=0, stream=False,
                return_token_ids=True)
    # Use the final 256 tokens of "1 2 ... 200" for the exact 8-token check.
    # Random token IDs in the separate stress run are unstable on upstream alone.
    if length == 256 and output == 8:
        body["prompt"] = json.loads(Path(__file__).with_name("count.json").read_text())
    if scored:
        body["prompt_logprobs"] = 1
    return body


def run_one(out, name, length, output, scored):
    body = make_body(length, output, scored)
    start = time.monotonic_ns()
    data = fetch(17800, "/v1/completions", body)
    end = time.monotonic_ns()
    (out / f"{name}.json").write_bytes(data)
    result = json.loads(data)
    require(not result.get("error") and len(result["choices"]) == 1, f"{name}: completion error")
    choice = result["choices"][0]
    usage = result["usage"]
    require(usage["prompt_tokens"] == length and usage["completion_tokens"] == output,
            f"{name}: wrong reported lengths")
    require(choice["prompt_token_ids"] == body["prompt"] and choice["finish_reason"] == "length"
            and len(choice["token_ids"]) == output, f"{name}: unexpected token IDs or finish")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        require(cached == 0 if scored else 0 < cached <= length, f"{name}: cached={cached}")
    if scored:
        rows = choice["prompt_logprobs"]
        require(len(rows) == length and rows[0] is None, f"{name}: wrong score shape")
        for i, token in enumerate(body["prompt"][1:], 1):
            score = rows[i][str(token)]["logprob"]
            require(math.isfinite(score) and score <= 1e-5, f"{name}: invalid score at {i}")
    return dict(name=name, start_ns=start, end_ns=end, prompt=length, scored=scored,
                cached=cached, token_ids=choice["token_ids"])


def group(out, name, specs, strict_bytes):
    before = snapshot()
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        jobs = [pool.submit(run_one, out, *specs[0])]
        if len(specs) > 1:
            time.sleep(0.2)
            jobs.append(pool.submit(run_one, out, *specs[1]))
        records = [job.result() for job in jobs]
    expected = sum(r["prompt"] for r in records if not r["scored"])
    deadline = time.monotonic() + 20
    while True:
        after = snapshot()
        delta = {side: {k: v - before[side][k] for k, v in row.items()}
                 for side, row in after.items()}
        finished = all(row["finished"] >= len(records) for row in delta.values())
        sent = delta["P"]["bytes_transferred_sum"]
        if (finished and (not expected or sent or not strict_bytes)) or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    overlap = min(r["end_ns"] for r in records) - max(r["start_ns"] for r in records)
    report = dict(before=before, after=after, delta=delta, requests=records,
                  in_flight_overlap_ms=overlap / 1e6 if len(records) > 1 else None)
    (out / f"{name}-details.json").write_text(json.dumps(report, indent=2))
    print(name, delta, "overlap ms:", report["in_flight_overlap_ms"], flush=True)
    require(all(row["finished"] == len(records) for row in delta.values()),
            f"{name}: concurrent unrelated traffic or missing P/D completion")
    require(all(v >= 0 for row in delta.values() for v in row.values()), "counter reset")
    require(all(v == 0 for row in delta.values() for k, v in row.items() if k.startswith("num_")),
            f"{name}: Mooncake transfer/receive failure or expiration")
    if strict_bytes:
        require(bool(sent) == bool(expected), f"{name}: unexpected P bytes {sent}")
    actual = delta["D"]["external_kv_transfer"]
    require(delta["D"]["local_cache_hit"] == 0 and expected - 1 <= actual <= expected,
            f"{name}: expected remote KV for {expected} tokens (allow last-token replay), saw {actual}")
    require(delta["D"]["local_compute"] + actual == sum(r["prompt"] for r in records),
            f"{name}: D prompt token counts disagree")
    require(overlap > 0, "no HTTP overlap, retry the pair after warmup")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--strict-bytes", action="store_true",
                        help="Also require timely P-side Mooncake transfer byte accounting.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for port in (17800, 17801, 17802):
        fetch(port, "/health")
    registration = json.loads(fetch(17803, "/query"))
    require(set(registration) == {"0"} and set(registration["0"]["worker_addr"]) ==
            {"0", "1", "2", "3"}, "P registration mismatch")
    ordinary, = group(args.output, "handoff", [("ordinary", 256, 8, False)], args.strict_bytes)
    scored, = group(args.output, "control", [("scored", 256, 8, True)], args.strict_bytes)
    require(ordinary["token_ids"] == [223, 643, 223, 939, 223, 9146, 223, 11154],
            "counting control should continue with 201 202 203 204")
    require(ordinary["token_ids"] == scored["token_ids"],
            "greedy token mismatch between PD and recompute, investigate before timing")
    group(args.output, "mixed", [("long_decode", 256, 48, False), ("prefill_score", 64, 4, True)],
          args.strict_bytes)
    print("PASS: isolated external KV, isolated recompute, concurrent HTTP pair", flush=True)


if __name__ == "__main__":
    main()
