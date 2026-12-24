"""Check identical 128K completions on an isolated local Splash server."""

import argparse
import http.client
import json
import secrets
import sys

if __package__:
    from . import muse_station, nano_station, qwen4_128k, station_client as client
else:
    import muse_station
    import nano_station
    import qwen4_128k
    import station_client as client

require = client.require
PROMPTS = {"qwen4": qwen4_128k.prompt, "muse": muse_station.prompt, "nano": nano_station.prompt}
COUNT = 131072
PREFIX = COUNT - 32
REPEATS = 4


def profile(family, state, ssd):
    """Keep the cache identity private and compare it across the entire series."""
    if family == "nano":
        nano_station.check_settings(state)
        require(state["kv"]["format"] in ("fp8_e4m3", "bf16"), "Unexpected Nano KV format")
        return state["instance"]["model"], state["kv"]["format"]
    require(state["ready"] and not state["weights"]["released"] and not state["weights"]["restoring"],
            "Load the model on an isolated server")
    require(not state["active_requests"] and not state["admission"]["waiting"], "Server is busy")
    require(state["thermal_state"] == "nominal" and state["memory_pressure"] == "normal",
            "Thermal or memory pressure during test")
    require(not state["metrics"]["metal_failures"] and not state["metrics"]["capacity_failures"],
            "Engine failure during test")
    disk = state["disk"]
    require(not ssd or (disk["persistent"] and disk["limit_bytes"] > 0),
            "Enable persistent caching with a positive disk budget")
    identity = state["identity"]
    plan = state["memory_plan"]
    name = plan["model"]["model_name"].split("/")[-1].lower()
    require(plan["budget"]["maximum_batch_width"] == 1 and state["gpu_share"]["percent"] == 100,
            "Use one request lane and full GPU share")
    require(state["maximum_context_tokens"] >= COUNT + client.OUTPUT_SIZE, "Insufficient context")
    require(identity["cache"]["activations"] == "bf16" and state["draft_context"]["block_rows"] == 8,
            "Expected BF16 activations and eight draft rows")
    if family == "qwen4":
        require(plan["model"]["model_name"] == qwen4_128k.MODEL
                and identity["kv"]["format"] == "nvfp4", "Expected Qwen4 Unbound with NVFP4")
    else:
        require("glimmer" in name and "1.5" in name and "q4_k" in name
                and identity["kv"]["format"] == "bf16" and state["verify_rows"] == "all",
                "Expected Muse Glimmer 1.5 Q4_K with BF16 and full verification")
    return (identity, state["maximum_context_tokens"], state["verify_rows"],
            state["instance"]["model"], disk["persistent"], disk["limit_bytes"])


def check_counters(before, after, source):
    def delta(group, key):
        return after[group][key] - before[group][key]

    cached = PREFIX if source else 0
    require(delta("metrics", "prefill_input_tokens") == COUNT - cached
            and delta("metrics", "decode_output_tokens") == client.OUTPUT_SIZE
            and delta("cache", "prompt_tokens") == COUNT, "Unexpected token counts or other traffic")
    require(delta("cache", "reused_tokens") == cached, "Unexpected prefix reuse")
    require(delta("cache", "reused_disk_tokens") == (PREFIX if source == "disk" else 0),
            "Unexpected SSD token count")
    if source == "disk":
        require(delta("state", "disk_hits") == 1 and delta("disk", "read_bytes") > 0,
                "SSD restore unconfirmed")


def run(family, url, ssd=False):
    require(not ssd or family != "nano", "Nano supports in-process replay only")
    _, ids, _ = PROMPTS[family]()
    require(len(ids) == COUNT, "Expected 128K token IDs")
    state = client.call(url, "/status")
    expected = profile(family, state, ssd)
    model = state["instance"]["model"]
    require(state["cache"]["prompt_tokens"] == 0, "Start a fresh test server")
    if family == "nano":
        state = nano_station.warm_up(url, model)
        require(profile(family, state, ssd) == expected, "Profile changed during warm-up")
    payload = dict(model=model, prompt=ids, max_tokens=client.OUTPUT_SIZE, temperature=0,
                   ignore_eos=True, cache_salt=secrets.token_hex(16))
    trials = []

    def measure(source):
        def validate(after):
            nonlocal state
            require(state["instance"]["id"] == after["instance"]["id"], "Unexpected server change")
            require(profile(family, after, ssd) == expected, "Server settings changed")
            check_counters(state, after, source)
            state = after

        row = client.measure(url, payload, bool(source), validate, family,
                             speculative=family != "nano", cache_source=source)
        require(row["cached_tokens"] == (PREFIX if source else 0), "Unexpected matched prefix")
        row.update(trial=source or "cold", prefill_tokens=COUNT - row["cached_tokens"])
        trials.append(row)

    measure(None)
    for _ in range(REPEATS):
        measure("memory")
    if ssd:
        print("Restart the isolated server with the same cache and settings. Press Enter when ready.",
              file=sys.stderr, flush=True)
        input()
        previous = state["instance"]["id"]
        state = client.call(url, "/status")
        require(profile(family, state, ssd) == expected, "Settings changed across restart")
        require(state["instance"]["id"] != previous and state["cache"]["prompt_tokens"] == 0
                and state["disk"]["taken_back"]["states"] > 0, "Expected a fresh process with saved states")
        measure("disk")

    answers = len({row["output_sha256"] for row in trials})
    return dict(model=family, context=state["maximum_context_tokens"], kv=state["kv"]["format"],
                verification=state["verify_rows"] if family != "nano" else "direct",
                cached_states=state["identity"]["cache"]["cached_states"] if family != "nano" else None,
                ssd="verified" if ssd else ("unsupported" if family == "nano" else "untested"),
                distinct_answers=answers, passed=answers == 1, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=PROMPTS)
    parser.add_argument("--run", required=True, metavar="ORIGIN", help="fresh local test server")
    parser.add_argument("--ssd", action="store_true", help="pause for a server restart and check SSD reuse")
    args = parser.parse_args()
    result = run(args.family, args.run, args.ssd)
    print(json.dumps(result), flush=True)
    require(result["passed"], "Cached completion differs from cold completion")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, EOFError, http.client.HTTPException) as error:
        sys.exit(f"Replay check stopped. {error}")
