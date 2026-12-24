"""Reproduce the 128K Mistral 5 Nano Unbound station benchmark.

The report body and coding instruction were tokenised separately with Tekken
v15, without special tokens. The offline generator needs only Python.
"""

import argparse
import hashlib
import http.client
import json
import secrets
import sys
import time

PROMPT_SIZE = 131072
IDS_SHA256 = "202cadf77ef42726a0e773a46f49423d7c6bc6a88edbb73dac8ec4cef7f6c431"
TEXT_SHA256 = "850010a632384e9819248fb0b81b49687c97009a7d2ff7e92712d4f068fe2f39"
INSTRUCTION = (
    "\nWrite a detailed Python program to analyze these reports, with tests and comments."
    "\nHere is the program:\n```python\n"
)
INSTRUCTION_IDS = (
    1010, 19089, 1263, 21867, 19553, 3967, 1376, 31951, 4202, 13500, 1044, 1724,
    14999, 1413, 20033, 1452, 22376, 1460, 1327, 3967, 1708, 2219, 33852, 1010,
)

# Token IDs for decimal strings 0 to 999, extracted from the first 1,000
# report indices in the recorded input.
NUMBER_IDS = (
    1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1585, 1787,
    1690, 1990, 1963, 1821, 1941, 2098, 2023, 2130, 1806, 2466, 2251, 2362,
    2147, 1964, 2499, 2454, 2443, 2660, 1895, 2815, 2622, 2086, 3096, 2697,
    2934, 2984, 3019, 3545, 2295, 4338, 4100, 4476, 2951, 2666, 3876, 3763,
    3331, 4002, 2057, 5702, 5692, 5977, 5890, 3248, 4440, 4802, 4650, 4909,
    2385, 7159, 7017, 6902, 2883, 3753, 3556, 4929, 4670, 5294, 3546, 7686,
    6952, 7951, 7640, 3439, 6382, 4210, 4390, 6100, 2749, 7531, 8061, 7938,
    7615, 4110, 5927, 5620, 3736, 5784, 2813, 7925, 8037, 8218, 8325, 2882,
    3205, 2751, 2457, 1967, 2270, 7910, 10430, 11980, 12223, 10830, 13303, 13547,
    12580, 13446, 7745, 8113, 12001, 14433, 13961, 12508, 14866, 15180, 15024, 14376,
    6103, 13546, 13685, 9768, 14385, 9584, 15151, 13425, 9947, 15612, 9877, 15117,
    16252, 16832, 17715, 14062, 17813, 18305, 17229, 17817, 9911, 17787, 17294, 18740,
    15222, 16607, 18848, 18302, 19115, 18335, 5673, 17486, 17183, 19102, 19540, 17359,
    19265, 20212, 20109, 19286, 9583, 19502, 19086, 19667, 20418, 17353, 20027, 19757,
    15192, 19630, 12817, 20255, 18792, 21294, 22037, 16468, 20618, 21505, 21702, 21400,
    7912, 21054, 21527, 22261, 22490, 19237, 23281, 23237, 21749, 21792, 14167, 21604,
    14466, 23207, 23412, 19996, 21614, 23285, 18300, 18509, 3280, 11232, 14973, 18505,
    17664, 18359, 19860, 21196, 20487, 22639, 12573, 17995, 18350, 20759, 22536, 18890,
    20523, 22874, 23528, 23498, 10838, 19632, 14497, 21520, 20590, 16916, 23683, 24896,
    23843, 24012, 13144, 20482, 21207, 22271, 16557, 20043, 24885, 26166, 25197, 25621,
    11323, 23941, 24343, 24781, 24074, 22175, 26223, 25294, 24848, 23540, 6645, 23197,
    22686, 24759, 23810, 9375, 10996, 25539, 27957, 22944, 16433, 21928, 26005, 27685,
    22663, 23535, 23766, 28618, 28104, 27557, 17095, 28239, 23799, 26648, 27512, 22164,
    28544, 29520, 24915, 28894, 14704, 29021, 28426, 29788, 29744, 25575, 29451, 28919,
    27154, 27997, 20074, 27363, 27707, 28297, 26440, 26312, 27663, 28277, 28759, 22739,
    4542, 17309, 20621, 22407, 19267, 22015, 19518, 25613, 23968, 28087, 18287, 22080,
    21910, 24632, 26649, 22649, 23999, 27524, 28467, 28166, 14242, 21588, 27534, 26884,
    23902, 22957, 29387, 30691, 29422, 29949, 18007, 25708, 26615, 4129, 29624, 26371,
    28603, 29616, 30574, 29261, 19124, 29855, 30584, 27608, 29452, 20500, 32419, 32227,
    32495, 30968, 11220, 27146, 29334, 29825, 31801, 27563, 31585, 32137, 33377, 32074,
    10845, 29442, 32790, 28757, 32899, 16878, 31486, 34282, 30617, 33619, 22685, 32071,
    32757, 32520, 32125, 21184, 32270, 32741, 24548, 31996, 18620, 26562, 35293, 33368,
    21667, 30237, 29769, 35001, 31658, 32266, 23065, 32536, 32218, 31703, 31650, 30079,
    32104, 33431, 30569, 27384, 4881, 16291, 25317, 24042, 16434, 27176, 29445, 32242,
    28697, 31080, 19697, 26025, 26691, 30320, 27179, 27386, 27514, 31561, 32816, 33698,
    18445, 28674, 28262, 32348, 31270, 28455, 34075, 35169, 33891, 32813, 11757, 24429,
    17376, 24869, 22124, 13859, 30913, 26855, 15539, 27940, 13151, 17834, 17042, 20935,
    18010, 27001, 31566, 29817, 30837, 26812, 12489, 29612, 34928, 34954, 33775, 32072,
    17635, 35024, 33558, 32626, 23980, 36525, 36720, 37010, 32751, 33383, 37396, 37342,
    36862, 38200, 26537, 35456, 35618, 29908, 36887, 29912, 34855, 38489, 38921, 36968,
    18385, 37190, 38104, 34794, 34304, 29230, 34778, 39644, 35556, 39931, 27121, 38253,
    36092, 38067, 37676, 31502, 37148, 39204, 37228, 28414, 3286, 21883, 27874, 29123,
    27365, 27056, 33207, 35229, 31629, 29556, 21919, 29002, 8824, 33429, 31652, 30750,
    33577, 36166, 34031, 33157, 19392, 26975, 32469, 34260, 33874, 26452, 36259, 34233,
    25466, 35044, 23643, 32444, 34188, 10842, 36289, 27229, 30073, 34004, 36569, 33276,
    20772, 36460, 37015, 33106, 34835, 33175, 36976, 37870, 36454, 36940, 15953, 33777,
    34587, 36668, 34495, 21986, 26533, 36596, 33658, 34892, 21585, 29857, 33197, 27773,
    36212, 31195, 33957, 28299, 35474, 39939, 25490, 33604, 38168, 40419, 35883, 31798,
    30113, 33908, 34639, 39569, 24743, 38054, 37256, 34589, 38013, 33986, 38668, 37632,
    35025, 37873, 28252, 36723, 32182, 37950, 38743, 32171, 38980, 39517, 35549, 31330,
    5530, 22967, 26153, 32158, 22222, 31943, 33011, 33941, 32046, 34680, 24853, 31299,
    31537, 35969, 38146, 25119, 34011, 35998, 33801, 39085, 25171, 34840, 35752, 36752,
    36321, 23918, 36410, 20195, 31336, 36581, 25234, 27145, 32570, 30045, 37160, 36104,
    29956, 37651, 40038, 30451, 20957, 33819, 35174, 37413, 25101, 27297, 28419, 31721,
    23987, 35053, 16923, 37920, 39163, 39363, 37067, 37271, 35176, 41137, 41125, 41031,
    26556, 39393, 36710, 41409, 39406, 37563, 13591, 23327, 39503, 37855, 30768, 40371,
    36977, 40485, 42666, 36662, 39433, 42330, 26331, 37562, 26412, 40016, 39985, 38280,
    32275, 38911, 36083, 42352, 36838, 38890, 30476, 42567, 42448, 42699, 41961, 40210,
    39047, 42571, 41928, 33234, 7658, 29684, 33785, 35898, 34620, 35777, 37536, 34332,
    37448, 37033, 27642, 33494, 36618, 38948, 37223, 37349, 39945, 38759, 36696, 40364,
    19003, 36256, 33789, 39564, 38404, 35808, 40916, 38345, 36007, 36651, 27446, 38852,
    36788, 41475, 41989, 37478, 39828, 37643, 42014, 44838, 28630, 38609, 40830, 42976,
    38856, 39003, 43152, 40254, 35911, 42245, 13424, 38545, 39382, 39466, 40925, 32081,
    39723, 41104, 38324, 43222, 28134, 37224, 38476, 42177, 41498, 35544, 40384, 37967,
    28581, 25449, 30319, 39324, 40433, 41704, 36705, 35194, 39097, 23414, 37162, 39489,
    25399, 34341, 38485, 36558, 29816, 38130, 37665, 36423, 31760, 21385, 31149, 36530,
    34762, 36708, 41346, 36272, 41097, 40277, 39743, 35081, 5902, 27809, 26031, 34630,
    35440, 34122, 28748, 37365, 32496, 36698, 27089, 34174, 32443, 37176, 37038, 33653,
    36066, 39652, 36571, 39474, 26341, 33850, 36135, 35381, 36638, 32553, 39690, 39316,
    36492, 39574, 26914, 36033, 36000, 32326, 39155, 36620, 37931, 39527, 39041, 39993,
    24317, 34883, 36158, 38099, 36377, 33952, 36796, 37938, 31065, 37113, 15016, 36009,
    35009, 37346, 36597, 34090, 34996, 33423, 36873, 33185, 26008, 33435, 34878, 29514,
    33316, 33663, 32596, 36424, 32098, 35522, 25882, 32233, 35079, 37206, 36716, 27971,
    34456, 34588, 34028, 35791, 23039, 33145, 33810, 34129, 31291, 32451, 33394, 34590,
    19069, 31510, 22756, 31785, 32840, 34654, 34104, 30845, 31003, 32173, 29722, 27964,
    7696, 22389, 26785, 27474, 27427, 25368, 27232, 25405, 27926, 27105, 21281, 22931,
    24372, 26835, 23939, 24478, 27108, 23647, 22259, 22906, 15894, 23924, 24833, 24908,
    24424, 21438, 24622, 20626, 22973, 22778, 17008, 23556, 23564, 22729, 23884, 23133,
    21128, 21436, 21352, 21108, 17627, 20670, 22071, 22380, 19966, 13245, 20407, 21379,
    20153, 18267, 12922, 21875, 21123, 21522, 20946, 20880, 19715, 20162, 18762, 19666,
    12911, 19183, 18912, 19620, 18459, 18294, 18592, 18945, 17474, 18355, 12706, 17730,
    17007, 17216, 17624, 15554, 16334, 16880, 11652, 14628, 10390, 14488, 14024, 14172,
    12894, 12174, 12877, 12190, 11865, 11809, 8513, 10893, 10558, 8833, 10396, 9482,
    9615, 9385, 8749, 6076,
)

# The last three digits of indices 1000 to 1099 span "000" to "099".
PADDED_IDS = (
    1860, 4076, 5430, 5505, 5767, 5320, 5459, 5326, 5056, 5168, 4241, 4682,
    4613, 4419, 4152, 3984, 3822, 3609, 3464, 3311, 3468, 3748, 4153, 3177,
    3813, 3327, 11234, 24668, 25773, 28207, 13909, 25013, 25133, 23774, 31393, 26653,
    30980, 33008, 32002, 30422, 17782, 23513, 29363, 6741, 17160, 29202, 34519, 33899,
    24982, 33665, 14073, 27087, 30703, 33215, 33855, 30157, 21608, 30608, 37135, 35841,
    18077, 31581, 20226, 33507, 26794, 32789, 32730, 34468, 34283, 38883, 23735, 32713,
    30490, 33477, 36925, 29751, 38644, 35928, 37759, 39373, 13598, 30877, 34042, 35093,
    38289, 35331, 34683, 41556, 35336, 37682, 24292, 31934, 28796, 32442, 35008, 37070,
    30016, 40862, 38788, 32613,
)


def report_number(i):
    """Tekken groups the digits from the right, retaining leading zeroes."""
    if i < 1000:
        return [NUMBER_IDS[i]]
    first, last = divmod(i, 1000)
    return [NUMBER_IDS[first], PADDED_IDS[last] if last < 100 else NUMBER_IDS[last]]


def prompt():
    """Check and return the exact station text, token IDs and JSON bytes."""
    text, ids = [], []
    for i in range(5741):
        station, am, pm = i % 71, i * 37 % 839, i * 53 % 647
        text.append(
            f"Report {i}: station {station} recorded {am} units in the morning and "
            f"{pm} units in the afternoon.\n"
        )
        ids.extend([
            17833, 1032, *report_number(i), 1058, 16939, 1032, NUMBER_IDS[station],
            26509, 1032, NUMBER_IDS[am], 18999, 1320, 1327, 30612, 1413, 1032,
            NUMBER_IDS[pm], 18999, 1320, 1327, 68248, 1452,
        ])
    # Five tokens fit before the instruction, including the final colon.
    text.extend(("Report 5741:", INSTRUCTION))
    ids.extend([17833, 1032, *report_number(5741), 1058, *INSTRUCTION_IDS])
    raw = "".join(text).encode("ascii")
    encoded = json.dumps(ids).encode("ascii")
    if len(ids) != PROMPT_SIZE:
        raise ValueError("Unexpected Nano prompt length")
    if hashlib.sha256(encoded).hexdigest() != IDS_SHA256:
        raise ValueError("Nano prompt IDs changed")
    if hashlib.sha256(raw).hexdigest() != TEXT_SHA256:
        raise ValueError("Nano prompt text changed")
    return raw, ids, encoded


def client():
    if __package__:
        from . import station_client
    else:
        import station_client
    return station_client


def check_settings(state):
    require = client().require
    target = state["instance"]["model"].lower()
    require("nano" in target and "unbound" in target, "Expected Nano Unbound")
    require(state["ready"] and not state["weights"]["released"]
            and not state["weights"]["restoring"], "Load the weights before timing")
    require(state["maximum_context_tokens"] == 262144, "Expected a 262144-token server limit")
    require(state["ane_ffn"]["state"] == "off" and state["gpu_share"]["percent"] == 100
            and not state["gpu_share"]["paused_ms"], "Disable ANE and use the full GPU share")
    require(state["disk"]["limit_bytes"] == 0, "Disable disk caching")
    require(state["thermal_state"] == "nominal" and state["memory_pressure"] == "normal",
            "Discard this trial due to thermal or memory pressure")
    require(not state["active_requests"] and not state["admission"]["waiting"],
            "Use an idle benchmark instance")
    require(not state["metrics"]["metal_failures"] and not state["metrics"]["capacity_failures"],
            "Discard this trial due to an engine failure")
    require(not state["metrics"]["drafted_tokens"], "Disable speculative decoding")


def warm_up(url, model):
    transport = client()
    state = transport.call(url, "/status")
    check_settings(state)
    transport.require(state["cache"]["prompt_tokens"] == 0, "Start a fresh Nano instance")
    warmup = dict(model=model, prompt=[1010, 1327, 1010], max_tokens=1, temperature=0,
                  ignore_eos=True, cache_salt=secrets.token_hex(16))
    reply = transport.call(url, "/v1/completions", warmup)
    transport.require(reply["usage"]["completion_tokens"] == 1, "Warm-up failed")
    time.sleep(3)
    state = transport.call(url, "/status")
    check_settings(state)
    transport.require(state["cache"]["prompt_tokens"] == 3, "Unexpected warm-up traffic")
    return state


def run(url, model, ids, *, replay=False):
    transport = client()
    state = warm_up(url, model)
    payload = dict(model=model, prompt=ids, max_tokens=128, temperature=0,
                   ignore_eos=True, cache_salt=secrets.token_hex(16))
    diagnostics = {}
    cold_state = None

    def validate_trial(final):
        nonlocal cold_state
        check_settings(final)
        before, after = state["metrics"], final["metrics"]
        transport.require(
            after["prefill_input_tokens"] - before["prefill_input_tokens"] == len(ids)
            and after["decode_output_tokens"] - before["decode_output_tokens"] == payload["max_tokens"],
            "Unexpected traffic during the trial",
        )
        # Saving state for the next turn is independent of a cold prompt's cache miss.
        key = "replay_state_publication_failures"
        diagnostics[key] = final["cache"][key] - state["cache"][key]
        cold_state = final

    label = "Mistral 5 Nano Unbound" if replay else model
    cold = transport.measure(url, payload, False, validate_trial, label, speculative=False) | diagnostics
    if not replay:
        return cold

    require = transport.require
    kv_format = cold_state["kv"]["format"]
    require(kv_format in ("fp8_e4m3", "bf16") and state["kv"]["format"] == kv_format,
            "Unexpected Nano KV format")
    key = "replay_state_publications"
    cold[key] = cold_state["cache"][key] - state["cache"][key]
    require(cold[key] > 0 and not cold["replay_state_publication_failures"],
            "No usable replay state was published")

    # Cache::extendMatch leaves the final input token for the first logit.
    # With the page-aligned station prompt that means prefilling one page.
    page = 32
    expected = PROMPT_SIZE - page

    def validate_replay(final):
        check_settings(final)
        require(final["kv"]["format"] == kv_format, "KV format changed during replay")

        def delta(group, field):
            return final[group][field] - cold_state[group][field]

        require(delta("cache", "hits") == 1 and delta("cache", "kv_hit_tokens") == expected
                and delta("cache", "reused_tokens") == expected, "Unexpected replay prefix")
        require(delta("cache", "prompt_tokens") == PROMPT_SIZE
                and delta("metrics", "prefill_input_tokens") == page
                and delta("metrics", "decode_output_tokens") == payload["max_tokens"],
                "Unexpected traffic during replay")

    warm = transport.measure(url, payload, True, validate_replay, label, speculative=False)
    require(warm["cached_tokens"] == expected, "Unexpected replay cache count")
    warm["trial"] = "identical replay"
    warm["prefill_tokens"] = warm["input_tokens"] - warm["cached_tokens"]
    warm["output_matches_cold"] = warm["output_sha256"] == cold["output_sha256"]
    return {"kv_format": kv_format, "cold": cold, "replay": warm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="write the synthetic prompt to stdout")
    mode.add_argument("--ids", action="store_true", help="write the exact JSON token array to stdout")
    mode.add_argument("--run", metavar="ORIGIN", help="measure a cold request on a fresh local server")
    parser.add_argument("--model", help="model name served by that instance")
    parser.add_argument("--replay", action="store_true", help="also time an identical cached request")
    args = parser.parse_args()
    if args.replay and not args.run:
        parser.error("--replay requires --run")
    if bool(args.model) != bool(args.run):
        parser.error("Use --run and --model together")
    raw, ids, encoded = prompt()
    if args.text or args.ids:
        sys.stdout.buffer.write(raw if args.text else encoded)
    elif args.run:
        result = run(args.run, args.model, ids, replay=args.replay)
        print(json.dumps(result), flush=True)
        if args.replay and not result["replay"]["output_matches_cold"]:
            raise ValueError("Replay output differs from cold output")
    else:
        print(f"128K verified  tokens={len(ids)}  ids_sha256={IDS_SHA256}  text_sha256={TEXT_SHA256}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, http.client.HTTPException) as error:
        sys.exit(f"Benchmark stopped. {error}")
