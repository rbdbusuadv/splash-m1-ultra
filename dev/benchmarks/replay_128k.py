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
CHUNK_PREFIX = COUNT - 4096
# The reviewed Muse reference is specific to the Q4_K_S v6 target at 512K capacity.
MUSE_TARGET = "Muse-Glimmer-1.5-30B-Uncensored.Q4_K_S.v6.gguf"
MUSE_TARGET_SHA256 = "f5d5b72d1dd4dcf46a4ba33a15489392e5f328fdf4225ed842ea58bef03a5ed9"
MUSE_COLD_SHA256 = "839940d63c1c29d7d21623362aab380b01ebc2afdc021ae9d4b6d28ea8de56b7"
# The original unaligned 128-token greedy completion, independent of the server under test.
QWEN_COLD_SHA256 = "5a00d1163e4b7ba260d89edf33eb4bc29aa655e0b8f0417178d4405a4815bac1"
# Separate end-to-end regression. Compare bytes only, never execute model output.
QWEN_PROGRAM_SHA256 = "b403be01f9bd94fa436f8bf9e357284d510488fc5bdca3cca14bad6963759a6e"
QWEN_PROGRAM_TOKENS = 1509
REPEATS = 4


def profile(family, state, ssd, *, muse_cold_chunk=False):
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
        if muse_cold_chunk:
            require(plan["model"]["model_name"].split("/")[-1] == MUSE_TARGET
                    and identity["kv"].get("target_model_sha256") == MUSE_TARGET_SHA256,
                    "Muse cold chunk replay requires the reviewed Q4_K_S v6 target")
            require(state["maximum_context_tokens"] == 524288,
                    "Muse cold chunk replay requires a 524288-token context")
    return (identity, state["maximum_context_tokens"], state["verify_rows"],
            state["instance"]["model"], disk["persistent"], disk["limit_bytes"])


def check_counters(before, after, source, prefix=PREFIX, output_size=client.OUTPUT_SIZE):
    def delta(group, key):
        return after[group][key] - before[group][key]

    cached = prefix if source else 0
    require(delta("metrics", "prefill_input_tokens") == COUNT - cached
            and delta("metrics", "decode_output_tokens") == output_size
            and delta("cache", "prompt_tokens") == COUNT, "Unexpected token counts or other traffic")
    require(delta("cache", "reused_tokens") == cached, "Unexpected prefix reuse")
    require(delta("cache", "reused_disk_tokens") == (prefix if source == "disk" else 0),
            "Unexpected SSD token count")
    if source == "disk":
        require(delta("state", "disk_hits") == 1 and delta("disk", "read_bytes") > 0,
                "SSD restore unconfirmed")


def run(family, url, ssd=False, *, qwen_cold_chunk=False, qwen_program=False, muse_cold_chunk=False):
    qwen_cold_chunk = qwen_cold_chunk or qwen_program
    output_size = QWEN_PROGRAM_TOKENS if qwen_program else client.OUTPUT_SIZE
    require(not qwen_cold_chunk or family == "qwen4", "--qwen-cold-chunk requires Qwen4")
    require(not muse_cold_chunk or family == "muse", "--muse-cold-chunk requires Muse")
    require(not ssd or family != "nano", "Nano supports in-process replay only")
    prefix = CHUNK_PREFIX if qwen_cold_chunk or muse_cold_chunk else PREFIX
    _, ids, _ = PROMPTS[family]()
    require(len(ids) == COUNT, "Expected 128K token IDs")
    state = client.call(url, "/status")
    expected = profile(family, state, ssd, muse_cold_chunk=muse_cold_chunk)
    if qwen_cold_chunk:
        require(state["verify_rows"] == "all" and state["identity"]["cache"]["cached_states"] == "exact",
                "Qwen4 cold chunk replay requires full verification and exact cached states")
    model = state["instance"]["model"]
    require(state["cache"]["prompt_tokens"] == 0, "Start a fresh test server")
    if family == "nano":
        state = nano_station.warm_up(url, model)
        require(profile(family, state, ssd) == expected, "Profile changed during warm-up")
    payload = dict(model=model, prompt=ids, max_tokens=client.OUTPUT_SIZE, temperature=0,
                   ignore_eos=True, cache_salt=secrets.token_hex(16))
    if qwen_program:
        require(state["maximum_context_tokens"] >= COUNT + 4096, "Insufficient program context")
        payload.update(max_tokens=4096, ignore_eos=False, stop=["```"])
    trials = []

    def measure(source):
        def validate(after):
            nonlocal state
            require(state["instance"]["id"] == after["instance"]["id"], "Unexpected server change")
            require(profile(family, after, ssd, muse_cold_chunk=muse_cold_chunk) == expected,
                    "Server settings changed")
            check_counters(state, after, source, prefix, output_size)
            state = after

        row = client.measure(url, payload, bool(source), validate, family,
                             speculative=family != "nano", cache_source=source, output_size=output_size,
                             finish_reason="stop" if qwen_program else "length")
        require(row["cached_tokens"] == (prefix if source else 0), "Unexpected matched prefix")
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
        require(profile(family, state, ssd, muse_cold_chunk=muse_cold_chunk) == expected,
                "Settings changed across restart")
        require(state["instance"]["id"] != previous and state["cache"]["prompt_tokens"] == 0
                and state["disk"]["taken_back"]["states"] > 0, "Expected a fresh process with saved states")
        measure("disk")

    answers = len({row["output_sha256"] for row in trials})
    result = dict(model=family, context=state["maximum_context_tokens"], kv=state["kv"]["format"],
                  verification=state["verify_rows"] if family != "nano" else "direct",
                  cached_states=state["identity"]["cache"]["cached_states"] if family != "nano" else None,
                  ssd="verified" if ssd else ("unsupported" if family == "nano" else "untested"),
                  distinct_answers=answers, passed=answers == 1, trials=trials)
    if qwen_cold_chunk or muse_cold_chunk:
        if muse_cold_chunk:
            reference = MUSE_COLD_SHA256
            result["reference"] = "muse-q4_k_s-v6-128"
        else:
            reference = QWEN_PROGRAM_SHA256 if qwen_program else QWEN_COLD_SHA256
            result["reference"] = "qwen4-program" if qwen_program else "qwen4-128"
        result["cold_reference_match"] = trials[0]["output_sha256"] == reference
        result["passed"] = answers == 1 and result["cold_reference_match"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=PROMPTS)
    parser.add_argument("--run", required=True, metavar="ORIGIN", help="fresh local test server")
    parser.add_argument("--ssd", action="store_true", help="pause for a server restart and check SSD reuse")
    parser.add_argument("--muse-cold-chunk", action="store_true",
                        help="require Muse Q4_K_S v6 with 524288 context, BF16, full verification, "
                             "a 4096-token replay and the original cold answer")
    parser.add_argument("--qwen-cold-chunk", action="store_true",
                        help="require Qwen4 full verification, exact states, a 4096-token replay "
                             "and the original cold answer")
    parser.add_argument("--qwen-program", action="store_true",
                        help="use the Qwen4 cold chunk checks and compare the complete program "
                             "against the reviewed reference instead of timing 128 output tokens")
    args = parser.parse_args()
    result = run(args.family, args.run, args.ssd, qwen_cold_chunk=args.qwen_cold_chunk,
                 qwen_program=args.qwen_program, muse_cold_chunk=args.muse_cold_chunk)
    print(json.dumps(result), flush=True)
    if args.qwen_cold_chunk or args.qwen_program:
        require(result["cold_reference_match"], "Qwen4 cold completion differs from the original cold answer")
    if args.muse_cold_chunk:
        require(result["cold_reference_match"], "Muse cold completion differs from the original cold answer")
    require(result["passed"], "Cached completion differs from cold completion")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, EOFError, http.client.HTTPException) as error:
        sys.exit(f"Replay check stopped. {error}")
