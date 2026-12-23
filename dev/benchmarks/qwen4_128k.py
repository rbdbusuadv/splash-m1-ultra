"""Reproduce the Qwen4 128K station benchmark. With no arguments, work offline."""

import argparse
import hashlib
import http.client
import json
import secrets
import sys

MODEL = "kelvincht/Qwen4-35B-A3B-Unbound-oQ45-Splash"
PROMPT_SIZE = 131_072
OUTPUT_SIZE = 128
IDS_SHA256 = "58655876df2decfe1de7bbc04684114dc97fa9adf3bc77345ecc2d37a59a7fce"
TEXT_SHA256 = "2a212d48a09c3d07930afb8803276bb93a2cb6921544b0a82aa636402b21ffcf"
INSTRUCTION = (
    "\nWrite a detailed Python program to analyze these reports, with tests and comments."
    "\nHere is the program:\n```python\n"
)
INSTRUCTION_IDS = [
    198, 7734, 264, 11346, 12654, 1957, 310, 22903, 1439, 6473, 11, 440, 6813,
    321, 5853, 13, 198, 8160, 369, 279, 1957, 25, 198, 71093, 12305, 198,
]
FOLLOW_UP = "\n# Provide only the totals per station in Python.\n"
FOLLOW_IDS = [198, 2, 38256, 1132, 279, 42199, 791, 7803, 303, 12654, 13, 198]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digits(number):
    # The Qwen4 tokenizer maps the digits 0 through 9 to IDs 15 through 24.
    return [15 + int(d) for d in str(number)]


def prompt():
    """Construct the pinned token stream without downloading a tokenizer or weights."""
    text = []
    ids = []
    for i in range(4325):
        station, am, pm = i % 71, (i * 37) % 839, (i * 53) % 647
        text.append(
            f"Report {i}: station {station} recorded {am} units in the morning and {pm} units"
        )
        ids.extend([
            10053, 220, *digits(i), 25, 7803, 220, *digits(station), 12076, 220,
            *digits(am), 7896, 303, 279, 6353, 321, 220, *digits(pm), 7896,
        ])
        # The historical input ends mid-report to fit the entire instruction.
        if i != 4324:
            text.append(" in the afternoon.\n")
            ids.extend([303, 279, 12967, 13, 198])
    text.append(INSTRUCTION)
    ids.extend(INSTRUCTION_IDS)
    raw = "".join(text).encode("ascii")
    require(len(ids) == PROMPT_SIZE, "Unexpected prompt length")
    require(hashlib.sha256(raw).hexdigest() == TEXT_SHA256, "Prompt text changed")
    encoded = json.dumps(ids).encode("ascii")
    require(hashlib.sha256(encoded).hexdigest() == IDS_SHA256, "Prompt IDs changed")
    return raw, ids, encoded


def check_settings(state):
    require(state["ready"], "Wait until the model is ready")
    plan = state["memory_plan"]
    cache = state["identity"]["cache"]
    require(plan["model"]["model_name"] == MODEL, "Expected Qwen4 Unbound oQ45")
    require(state["maximum_context_tokens"] == 524288, "Expected a 512K limit")
    require(plan["budget"]["maximum_batch_width"] == 1, "Use a single request lane")
    require(state["identity"]["kv"]["format"] == "nvfp4", "Expected NVFP4 KV")
    require(plan["model"]["state_format"] == "fp32", "Expected FP32 state")
    require(cache["activations"] == "bf16" and cache["cached_states"] == "int8",
            "Expected BF16 activations and INT8 cached states")
    require(state["verify_rows"] == "auto" and state["draft_context"]["block_rows"] == 8,
            "Expected automatic verification with an eight-row draft")
    require(state["disk"]["limit_bytes"] == 0, "Disable disk caching on the test instance")
    require(state["gpu_share"]["percent"] == 100, "Use the full GPU share")
    require(state["thermal_state"] == "nominal" and state["memory_pressure"] == "normal",
            "Discard this trial due to thermal or memory pressure")


def client():
    if __package__:
        from . import station_client
    else:
        import station_client
    return station_client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="write the synthetic prompt to stdout")
    mode.add_argument("--ids", action="store_true", help="write the exact JSON token array to stdout")
    mode.add_argument("--run", metavar="ORIGIN", help="send one cold request to a test server")
    parser.add_argument("--model", default=MODEL, help="override the served model alias")
    parser.add_argument("--follow-up", action="store_true", help="also measure a cached follow-up")
    args = parser.parse_args()
    if args.follow_up and not args.run:
        parser.error("--follow-up requires --run")
    text, ids, encoded = prompt()
    if args.text or args.ids:
        sys.stdout.buffer.write(text if args.text else encoded)
    elif args.run:
        state = client().call(args.run, "/status")
        check_settings(state)
        require(state["cache"]["prompt_tokens"] == 0, "Start a fresh benchmark instance")
        payload = dict(model=args.model, prompt=ids, max_tokens=OUTPUT_SIZE,
                       temperature=0, ignore_eos=True, cache_salt=secrets.token_hex(16))
        print(json.dumps(client().measure(args.run, payload, False, check_settings, MODEL)), flush=True)
        if args.follow_up:
            payload["prompt"] = ids + FOLLOW_IDS
            print(json.dumps(client().measure(args.run, payload, True, check_settings, MODEL)))
    else:
        print(f"Verified {len(ids):,} input tokens. SHA-256 of the JSON token array {IDS_SHA256}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, http.client.HTTPException) as error:
        sys.exit(f"Benchmark stopped. {error}")
