"""Common local HTTP transport and measurements for the station benchmarks."""

import hashlib
import http.client
import ipaddress
import json
import os
import time
import urllib.parse

OUTPUT_SIZE = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def connection(url):
    server = urllib.parse.urlsplit(url)
    require(
        server.scheme == "http" and server.hostname and server.port
        and ipaddress.ip_address(server.hostname).is_loopback
        and "@" not in server.netloc
        and server.path in ("", "/") and not server.query and not server.fragment,
        "Use an isolated local HTTP origin with a numeric loopback address and explicit port",
    )
    return http.client.HTTPConnection(server.hostname, server.port, timeout=14400)


def call(url, path, payload=None):
    conn = connection(url)
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("SPLASH_BENCH_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        body = None if payload is None else json.dumps(payload).encode()
        conn.request("GET" if body is None else "POST", path, body, headers)
        reply = conn.getresponse()
        require(reply.status == 200, f"{path} returned HTTP {reply.status}")
        return json.load(reply)
    finally:
        conn.close()


def measure(url, payload, warm, validate, model, *, speculative=True, cache_source="memory",
            output_size=OUTPUT_SIZE, finish_reason="length"):
    start = time.monotonic()
    reply = call(url, "/v1/completions", payload)
    wall = time.monotonic() - start
    state = call(url, "/status")
    validate(state)
    usage, timings, metrics = reply["usage"], reply["timings"], reply["metrics"]
    details = usage["prompt_tokens_details"]
    count = len(payload["prompt"])
    require(usage["prompt_tokens"] == timings["prompt_n"] == count, "Unexpected input count")
    require(usage["completion_tokens"] == timings["predicted_n"] == output_size,
            "Unexpected output count")
    cached = details["cached_tokens"]
    require(reply["choices"][0]["finish_reason"] == finish_reason, "Unexpected stop reason")
    require(cached == timings["cache_n"] == metrics["cache"]["matched_tokens"],
            "Inconsistent cache accounting")
    require(not details.get("lost_state"), "Lost a cached state")
    if warm:
        require(cache_source in ("memory", "disk") and cached > 0
                and details["state_source"] == cache_source, f"Expected {cache_source} reuse")
    else:
        require(cached == details["prefix_tokens"] == metrics["cache"]["deduplicated_tokens"] == 0
                and metrics["cache"]["status"] == "miss", "Discard this trial due to cache reuse")
    if speculative:
        spec = metrics["speculation"]
        require(spec["drafted_tokens"] > 0, "Expected speculative decoding")
        cores = state["memory_plan"]["device"]["gpu_core_count"]
    else:
        require(not metrics.get("speculation") and not timings.get("draft_n"),
                "Expected direct decoding")
        spec = dict(drafted_tokens=0, accepted_draft_tokens=0, cycles=0)
        # The single-sequence Nano engine omits the memory plan from /status.
        plan = state.get("memory_plan") or {}
        cores = plan.get("device", {}).get("gpu_core_count")
    return {
        "trial": "cached follow-up" if warm else "cold",
        "model": model, "gpu_cores": cores,
        "input_tokens": count, "output_tokens": output_size, "cached_tokens": cached,
        "prefill_tps": timings["prompt_per_second"], "generation_tps": timings["predicted_per_second"],
        "ttft_ms": metrics["request_latency"]["ttft_ms"], "wall_s": wall,
        "peak_gib": state["memory_actual"]["peak_bytes"] / (2**30),
        "accepted": spec["accepted_draft_tokens"], "proposed": spec["drafted_tokens"],
        "cycles": spec["cycles"],
        "output_sha256": hashlib.sha256(reply["choices"][0]["text"].encode()).hexdigest(),
    }
