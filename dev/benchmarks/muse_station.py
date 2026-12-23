"""Reproduce the synthetic Muse Glimmer 1.5 station prompts offline.

With no arguments, verify all three sizes. Use --size 16 --ids for the
original JSON token stream or --size 16 --text for its readable form.
The report body and instruction were tokenized separately without special
tokens. Use the IDs directly to preserve the original benchmark input.
"""

import argparse
import hashlib
import http.client
import json
import secrets
import sys
from itertools import islice


IDS_SHA256 = {
    8: "cb83f7c696dfdba5e8ca3c1c5d66ad469013f54013a24e5c9c5d8017b03cccd1",
    16: "ce6bbc508341c4fcc9e14cda38be75ac24257c476111b63a968e3da36912a37a",
    128: "afadb4fa632b277068956e85e50dd5c46be7e6d4ac454ad9fd80d3968a4deb2e",
}
TEXT_SHA256 = {
    8: "4b1e1a89a4b76e3c59b595adb00cf22d047ff561b24f2c46cb97f916fcc5f3ea",
    16: "9aeafe9869e3561ae6fd326abfb100490e46f50c58076c893e070f90d390de75",
    128: "850010a632384e9819248fb0b81b49687c97009a7d2ff7e92712d4f068fe2f39",
}
INSTRUCTION = (
    "\nWrite a detailed Python program to analyze these reports, with tests and comments."
    "\nHere is the program:\n```python\n"
)
INSTRUCTION_IDS = (
    198, 10064, 262, 15044, 13940, 2968, 328, 21305, 2037, 14872, 24, 517,
    9144, 341, 14471, 335, 13585, 373, 290, 2968, 600, 1488, 14343, 198,
)

# Decimal IDs for 0 through 999. Each occurs as the report number in the
# first 1,000 records of the 128K fixture, at offset 22 * number + 2.
# Only four-digit report numbers need a second token for the last digit.
NUMBER_IDS = (
    28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 580, 825,
    738, 974, 981, 859, 923, 1087, 941, 656, 451, 1699, 1368, 1504,
    1226, 963, 1742, 1704, 1675, 1813, 1028, 2330, 1271, 1922, 2380, 2080,
    2311, 2343, 2464, 2659, 1391, 4040, 3763, 4073, 2859, 2127, 3441, 3299,
    2768, 3302, 1175, 5219, 5023, 5229, 5179, 2742, 4329, 4104, 4238, 3933,
    1642, 6670, 6561, 6536, 1915, 3195, 3284, 3804, 3991, 4798, 2613, 7193,
    6168, 7392, 7241, 2530, 5953, 3923, 4293, 6265, 1982, 6879, 7090, 7236,
    6601, 3681, 5181, 5448, 3442, 6189, 2310, 7572, 7290, 7850, 7897, 3461,
    5411, 5128, 4548, 1985, 1135, 6169, 6368, 9859, 10035, 9133, 10840, 11176,
    9105, 11025, 6539, 7901, 9815, 12072, 12198, 10724, 12201, 12635, 13068, 12860,
    5060, 11684, 12098, 7235, 13082, 8310, 13636, 10937, 7325, 14336, 8552, 13336,
    13348, 13714, 14587, 12571, 14186, 14935, 15309, 14919, 8371, 13944, 14375, 14988,
    12575, 14054, 16088, 15654, 15960, 15602, 4618, 14751, 14385, 14937, 15989, 14388,
    15201, 16499, 16535, 16214, 7851, 15520, 15030, 15515, 16102, 14401, 16224, 16089,
    12844, 16320, 10581, 15742, 14755, 16666, 16500, 12895, 15216, 15346, 14873, 14202,
    6092, 12858, 13061, 13162, 12733, 11494, 11482, 11262, 10576, 10185, 7083, 7284,
    6363, 6749, 5948, 5969, 4867, 4002, 3153, 1990, 926, 703, 837, 11384,
    12264, 15259, 18751, 19001, 18182, 19970, 11413, 16881, 17003, 19861, 18360, 18238,
    18557, 21486, 21856, 22169, 11232, 19542, 15240, 20781, 18998, 16315, 22516, 22997,
    22129, 22954, 13364, 19680, 19826, 21422, 19414, 19944, 23736, 23482, 22515, 23637,
    10968, 21936, 21100, 23151, 23266, 20091, 24391, 23397, 24183, 23118, 6068, 22056,
    20716, 21745, 21161, 5818, 6506, 25892, 23077, 25113, 15749, 25944, 22883, 25845,
    21462, 23173, 27077, 27278, 27817, 28315, 15381, 26759, 25655, 23926, 28723, 21803,
    28483, 27979, 28602, 28751, 15463, 24588, 27482, 26632, 29739, 24658, 28092, 28693,
    25025, 28922, 21011, 28814, 27940, 27610, 28986, 27243, 28590, 30111, 27176, 25492,
    3813, 20084, 21966, 23117, 21517, 23643, 23548, 25207, 25179, 27965, 18194, 24476,
    21325, 26729, 27401, 24110, 25684, 29959, 29922, 29007, 13579, 24234, 26067, 26957,
    27586, 23325, 30287, 26245, 28653, 31395, 16818, 27378, 28932, 12325, 30318, 27624,
    29106, 29650, 30228, 29302, 20718, 28732, 29333, 28517, 29412, 22766, 29353, 29966,
    33803, 31754, 11123, 29373, 29738, 30747, 31509, 29394, 32622, 32610, 28022, 32822,
    10037, 31793, 33089, 31974, 29479, 16233, 32467, 34321, 32925, 34928, 22282, 32345,
    33036, 31172, 32148, 20171, 32528, 33122, 34108, 34993, 20137, 33605, 34408, 34942,
    22356, 31290, 29393, 34915, 33925, 34521, 24087, 35536, 35169, 27555, 33873, 33081,
    33783, 36180, 35012, 30252, 4270, 15804, 26712, 24388, 14857, 27432, 29724, 30810,
    31192, 21435, 22901, 30728, 29699, 30943, 29695, 28785, 30929, 32552, 35466, 33448,
    19176, 31316, 29845, 33079, 32588, 26575, 34939, 37185, 31527, 30603, 22783, 33026,
    26892, 33088, 35496, 31137, 37118, 35436, 35980, 35730, 22709, 31886, 33178, 30078,
    25085, 33506, 39381, 38257, 34468, 38217, 13007, 34518, 35613, 32015, 34190, 33427,
    19596, 37467, 37372, 38643, 24704, 36176, 36304, 37602, 36585, 35023, 38352, 37280,
    36907, 38780, 26569, 36514, 36378, 35738, 37483, 31773, 36273, 38589, 38872, 38427,
    17901, 37305, 38812, 37577, 36679, 33626, 38565, 40103, 35756, 41441, 28450, 39464,
    38636, 40143, 39301, 35448, 35418, 41732, 40281, 30280, 2932, 25533, 31288, 31334,
    31803, 29077, 34687, 37157, 34989, 25244, 24678, 32651, 14274, 37660, 37549, 32765,
    35993, 37926, 37166, 36135, 23228, 35952, 35311, 37941, 36311, 30354, 40788, 38856,
    35679, 37782, 27689, 35886, 35281, 36878, 40845, 37548, 36220, 34567, 40458, 40877,
    24641, 37594, 40897, 35062, 38292, 35895, 38947, 42359, 43364, 38745, 18060, 38693,
    38808, 41351, 39062, 23128, 37246, 42200, 41646, 36519, 23906, 40264, 33475, 42070,
    40684, 37172, 41365, 34217, 40697, 42502, 27201, 35453, 39391, 39053, 40294, 34998,
    35035, 43211, 43558, 44952, 27429, 43072, 44205, 43073, 44010, 39182, 40253, 40211,
    41269, 39596, 32946, 45150, 28821, 42089, 43597, 39524, 43145, 39213, 43003, 36922,
    5839, 31605, 36070, 39063, 37358, 37203, 37421, 42851, 39139, 35325, 27795, 39228,
    38193, 41884, 40082, 37679, 39679, 38426, 40988, 42496, 27641, 32981, 37930, 43708,
    40731, 23974, 41757, 42092, 42521, 43700, 29245, 42029, 40361, 41978, 46164, 43157,
    40786, 39390, 46350, 39789, 22596, 42943, 43312, 42262, 35088, 37319, 45353, 44101,
    41852, 45113, 18916, 41499, 42842, 40488, 42142, 30299, 40216, 45519, 44865, 46572,
    29043, 44848, 44877, 45986, 45461, 42375, 17597, 31348, 45871, 46707, 33673, 43069,
    40478, 45010, 45771, 38970, 45246, 46524, 36077, 44160, 27601, 47006, 46149, 45940,
    43497, 42834, 37948, 37950, 42394, 47774, 34053, 46983, 47591, 47059, 49394, 44943,
    42004, 48950, 50756, 43180, 7996, 36316, 41046, 39761, 40145, 41595, 45122, 38645,
    42224, 46566, 32561, 41173, 40408, 43928, 41707, 42384, 42989, 45974, 40234, 43138,
    19510, 33100, 42699, 47110, 45580, 41727, 46349, 42027, 42231, 42314, 33761, 47470,
    43728, 46699, 44347, 43965, 44697, 35655, 32969, 47228, 32415, 45012, 47278, 47060,
    45087, 42103, 48188, 43544, 39130, 44871, 14858, 40486, 43596, 46245, 42626, 40844,
    44960, 42608, 47442, 48083, 29944, 47770, 43919, 48121, 45692, 37434, 49593, 42347,
    30047, 46814, 33203, 45993, 42691, 46063, 48382, 42849, 43755, 25522, 47328, 48878,
    32814, 42880, 46335, 52238, 42820, 43012, 46730, 42727, 51039, 30054, 37330, 50044,
    44729, 48853, 52761, 48866, 48506, 46915, 49034, 43040, 6290, 36226, 25110, 41301,
    40710, 40544, 41900, 45043, 20849, 43499, 32162, 41893, 36418, 47053, 40314, 44741,
    41968, 46786, 41050, 32924, 31740, 40266, 40712, 47405, 46661, 40812, 39539, 51166,
    44162, 52831, 37016, 49769, 47333, 38972, 41192, 46387, 50382, 50053, 46805, 45683,
    30817, 47047, 49465, 33634, 46032, 45869, 44235, 50492, 45457, 52114, 20981, 49469,
    47939, 49949, 46213, 44329, 41089, 36741, 44233, 47199, 31231, 50541, 47730, 51507,
    37097, 46195, 46386, 52757, 48885, 53013, 32801, 47947, 49781, 48352, 48387, 31004,
    45777, 47530, 49196, 46317, 31308, 51863, 46801, 50010, 45962, 34533, 51699, 50086,
    22941, 49123, 37425, 50624, 51389, 52815, 50849, 47121, 49212, 50894, 50187, 44756,
    9167, 36561, 40411, 43345, 46518, 44760, 41793, 44083, 48865, 39696, 34666, 34296,
    42545, 46260, 46133, 44496, 48053, 49762, 51833, 45984, 32090, 44041, 46375, 46057,
    50851, 43082, 51415, 54682, 47551, 49900, 37452, 48587, 50548, 50298, 49505, 45132,
    48984, 44886, 49927, 48213, 36524, 48225, 53242, 49042, 48595, 49159, 50293, 51896,
    53570, 47039, 26863, 45482, 49005, 44875, 50770, 50264, 51868, 52398, 52501, 50174,
    25421, 47833, 48241, 50081, 53172, 47886, 46404, 49202, 48070, 47662, 36954, 49666,
    46939, 50494, 52056, 45108, 42720, 51623, 25560, 49063, 32596, 49389, 52545, 47997,
    46284, 47625, 52227, 41834, 47734, 47153, 30284, 45950, 44900, 44398, 48466, 38721,
    37347, 38348, 32748, 7406,
)


def number(value):
    if value >= 1000:
        prefix, value = divmod(value, 10)
        yield str(prefix), NUMBER_IDS[prefix]
    yield str(value), NUMBER_IDS[value]


def reports():
    """Yield the text and token ID of each piece of the station reports."""
    for i in range(6800):
        yield from (
            ("Report", 11498), (" ", 220), *number(i), (":", 38),
            (" station", 12003), (" ", 220), *number(i % 71),
            (" recorded", 16840), (" ", 220), *number(i * 37 % 839),
            (" units", 5945), (" in", 310), (" the", 290), (" morning", 17256),
            (" and", 341), (" ", 220), *number(i * 53 % 647),
            (" units", 5945), (" in", 310), (" the", 290), (" afternoon", 35005),
            (".\n", 335),
        )


def prompt(size):
    """Check and return the ASCII text, integer IDs and original JSON bytes."""
    if size not in IDS_SHA256:
        raise ValueError("Expected a size of 8K, 16K or 128K")
    # The prefix ends mid-report. Keep even a trailing space before the suffix.
    count = size * 1024
    pieces, ids = [], []
    for piece, token_id in islice(reports(), count - len(INSTRUCTION_IDS)):
        pieces.append(piece)
        ids.append(token_id)
    ids.extend(INSTRUCTION_IDS)
    pieces.append(INSTRUCTION)
    raw = "".join(pieces).encode("ascii")
    encoded = json.dumps(ids).encode("ascii")
    if len(ids) != count:
        raise ValueError(f"Unexpected {size}K prompt length")
    if hashlib.sha256(encoded).hexdigest() != IDS_SHA256[size]:
        raise ValueError(f"{size}K prompt IDs changed")
    if hashlib.sha256(raw).hexdigest() != TEXT_SHA256[size]:
        raise ValueError(f"{size}K prompt text changed")
    return raw, ids, encoded


def check_settings(state, size):
    if not state["ready"]:
        raise ValueError("Wait until the model is ready")
    plan = state["memory_plan"]
    name = plan["model"]["model_name"].split("/")[-1].lower()
    if "glimmer" not in name or "1.5" not in name or "q4_k" not in name:
        raise ValueError("Expected Muse Glimmer 1.5 Q4_K")
    if state["maximum_context_tokens"] != size * 1024 + 1024:
        raise ValueError("Allow exactly 1,024 tokens beyond the prompt")
    if plan["budget"]["maximum_batch_width"] != 1 or state["gpu_share"]["percent"] != 100:
        raise ValueError("Use one request lane and the full GPU share")
    if state["identity"]["kv"]["format"] != "bf16" or state["identity"]["cache"]["activations"] != "bf16":
        raise ValueError("Expected BF16 KV and activations")
    if state["verify_rows"] != "all" or state["draft_context"]["block_rows"] != 8:
        raise ValueError("Expected full verification with an eight-row draft")
    if state["disk"]["limit_bytes"] or state["ane_ffn"]["state"] != "off":
        raise ValueError("Disable disk caching and ANE on the benchmark instance")
    if state["thermal_state"] != "nominal" or state["memory_pressure"] != "normal":
        raise ValueError("Discard this trial due to thermal or memory pressure")


def run(url, model, size):
    if __package__:
        from . import station_client as client
    else:
        import station_client as client

    def validate(state):
        check_settings(state, size)

    validate(client.call(url, "/status"))
    _, ids, _ = prompt(size)
    payload = dict(model=model, prompt=ids, max_tokens=client.OUTPUT_SIZE,
                   temperature=0, ignore_eos=True, cache_salt=secrets.token_hex(16))
    print(json.dumps(client.measure(url, payload, False, validate, "Muse Glimmer 1.5 30B Q4_K")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=tuple(IDS_SHA256),
                        help="prompt size in units of 1,024 tokens (default 8 for output)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="write the synthetic prompt to stdout")
    mode.add_argument("--ids", action="store_true", help="write the exact JSON token array to stdout")
    mode.add_argument("--verify", action="store_true", help="verify hashes and lengths (default)")
    mode.add_argument("--run", metavar="ORIGIN", help="send one uncached request to a local test server")
    parser.add_argument("--model", help="served Muse model name, required with --run")
    args = parser.parse_args()
    if args.run:
        if not args.size or not args.model:
            parser.error("--run needs an explicit --size and --model")
        run(args.run, args.model, args.size)
        return
    if args.text or args.ids:
        raw, _, encoded = prompt(args.size or 8)
        sys.stdout.buffer.write(raw if args.text else encoded)
        return

    for size in (args.size,) if args.size else IDS_SHA256:
        raw, ids, encoded = prompt(size)
        print(f"{size}K verified  tokens={len(ids)}  ids_sha256={hashlib.sha256(encoded).hexdigest()}"
              f"  text_sha256={hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, http.client.HTTPException) as error:
        sys.exit(f"Benchmark stopped. {error}")
