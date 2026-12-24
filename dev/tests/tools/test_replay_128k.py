import copy
import hashlib
import io
import json
import unittest
from unittest.mock import patch

from dev.benchmarks import replay_128k as bench


def status(family, muse_cold_chunk=False):
    qwen = family == "qwen4"
    nano = family == "nano"
    name = {"qwen4": bench.qwen4_128k.MODEL, "muse": "Muse-Glimmer-1.5-Q4_K_S",
            "nano": "Mistral-5-Nano-Unbound"}[family]
    kv = {"format": "fp8_e4m3" if nano else "nvfp4" if qwen else "bf16"}
    if muse_cold_chunk:
        name = "models/Muse-Glimmer-1.5-30B-Uncensored.Q4_K_S.v6.gguf"
        kv["target_model_sha256"] = "f5d5b72d1dd4dcf46a4ba33a15489392e5f328fdf4225ed842ea58bef03a5ed9"
    return {
        "instance": {"id": "first", "model": name}, "ready": True,
        "weights": {"released": False, "restoring": False}, "kv": kv,
        "thermal_state": "nominal", "memory_pressure": "normal",
        "active_requests": [], "admission": {"waiting": 0},
        "gpu_share": {"percent": 100, "paused_ms": 0}, "ane_ffn": {"state": "off"},
        "memory_actual": {"peak_bytes": 2**30}, "maximum_context_tokens": 262144 if nano else 524288,
        "metrics": dict(metal_failures=0, capacity_failures=0, drafted_tokens=0,
                        prefill_input_tokens=0, decode_output_tokens=0),
        "cache": dict(prompt_tokens=0, reused_tokens=0, reused_disk_tokens=0),
        "state": {"disk_hits": 0}, "disk": dict(limit_bytes=0 if nano else 2**35, persistent=not nano,
                                                read_bytes=0, taken_back={"states": 0}),
        "identity": {"kv": kv, "cache": {"activations": "bf16", "cached_states": "exact" if qwen else "none"}},
        "memory_plan": {"model": {"model_name": name}, "budget": {"maximum_batch_width": 1},
                        "device": {"gpu_core_count": 48}},
        "verify_rows": "all", "draft_context": {"block_rows": 8},
    }


class ReplayTests(unittest.TestCase):
    def exercise(self, family, *, fault=None, ssd=True, cold_chunk=False, program=False, muse_cold_chunk=False):
        state = status(family, muse_cold_chunk)
        if fault == "target name":
            state["memory_plan"]["model"]["model_name"] = "Muse-Glimmer-1.5-30B-Uncensored.Q4_K_S.v5.gguf"
        if fault == "target hash":
            state["identity"]["kv"]["target_model_sha256"] = "0" * 64
        if fault == "other context":
            state["maximum_context_tokens"] = 262144
        if fault == "fp8":
            state["identity"]["kv"]["format"] = "fp8_e4m3"
        if fault == "auto":
            state["verify_rows"] = "auto"
        if fault == "int8":
            state["identity"]["cache"]["cached_states"] = "int8"
        self.requests = []
        self.output = io.StringIO()

        def restart():
            state.update(status(family, muse_cold_chunk))
            if fault == "changed name":
                state["memory_plan"]["model"]["model_name"] = "Muse-Glimmer-1.5-Q4_K"
            state["instance"]["id"] = "first" if fault == "no restart" else "second"
            state["disk"]["taken_back"]["states"] = 1
            if fault == "settings":
                state["identity"]["cache"]["cached_states"] = "int8"

        def call(url, path, data=None):
            if path == "/status":
                return copy.deepcopy(state)
            self.assertEqual(path, "/v1/completions")
            if data["max_tokens"] == 1:
                self.assertEqual(family, "nano")
                state["cache"]["prompt_tokens"] += 3
                return {"usage": {"completion_tokens": 1}}
            self.requests.append(data.copy())
            disk = state["instance"]["id"] == "second"
            prefix = 126976 if (cold_chunk or program or muse_cold_chunk) and fault != "old prefix" else 131040
            cached = prefix if len(self.requests) > 1 else 0
            source = "disk" if disk else "memory" if cached else None
            if disk:
                state["state"]["disk_hits"] += 1
                state["disk"]["read_bytes"] += int(fault != "no read")
                state["cache"]["reused_disk_tokens"] += 131040 if fault == "disk count" else cached
                if fault == "wrong source":
                    source = "memory"
            state["cache"]["reused_tokens"] += cached + int(fault == "reuse count" and cached > 0)
            state["cache"]["prompt_tokens"] += 131072
            state["metrics"]["prefill_input_tokens"] += 131072 - cached + int(fault == "traffic")
            size = 1509 if program else 128
            state["metrics"]["decode_output_tokens"] += size
            reason = "stop" if program and fault != "cut" else "length"
            if fault == "reported prefix" and cached:
                cached = 131040
            details = dict(cached_tokens=cached, state_source=source, prefix_tokens=cached,
                           lost_state=fault == "lost")
            metrics = {"request_latency": {"ttft_ms": 1},
                       "cache": dict(status="hit" if cached else "miss", matched_tokens=cached,
                                     deduplicated_tokens=0)}
            if family != "nano":
                metrics["speculation"] = dict(drafted_tokens=140, accepted_draft_tokens=90, cycles=24)
            changed = (fault == "ram" and len(self.requests) == 4) or (fault == "ssd" and disk)
            return {"choices": [dict(text="answer " if changed else "answer", finish_reason=reason)],
                    "usage": dict(prompt_tokens=131072, completion_tokens=size, prompt_tokens_details=details),
                    "metrics": metrics, "timings": dict(prompt_n=131072, predicted_n=size, cache_n=cached,
                                                        prompt_per_second=900, predicted_per_second=120)}

        args = ["replay", family, "--run", "test"] + (["--ssd"] if ssd else [])
        if program:
            args.append("--qwen-program")
        if cold_chunk:
            args.append("--qwen-cold-chunk")
        if muse_cold_chunk:
            args.append("--muse-cold-chunk")
        with patch.object(bench.client, "call", call), patch("builtins.input", restart), \
                patch.object(bench.nano_station.time, "sleep"), patch("sys.argv", args), \
                patch("sys.stdout", self.output), patch("sys.stderr", io.StringIO()):
            bench.main()
        return json.loads(self.output.getvalue())

    def test_all_families(self):
        for family in bench.PROMPTS:
            with self.subTest(family=family):
                result = self.exercise(family, ssd=family != "nano")
                self.assertTrue(result["passed"])
                self.assertNotIn("cold_reference_match", result)
                self.assertEqual(result["ssd"], "unsupported" if family == "nano" else "verified")
                expected = ["cold"] + ["memory"] * 4 + (["disk"] if family != "nano" else [])
                self.assertEqual([row["trial"] for row in result["trials"]], expected)
                initial = self.requests[0]
                self.assertEqual(initial["prompt"], bench.PROMPTS[family]()[1])
                self.assertEqual((initial["temperature"], initial["max_tokens"], initial["ignore_eos"]),
                                 (0, 128, True))
                self.assertTrue(all(data == initial for data in self.requests))
                self.assertNotIn(initial["cache_salt"], self.output.getvalue())
                self.assertNotIn("answer ", self.output.getvalue())

    def test_muse_cold_chunk_replays_and_checks_reference(self):
        with patch.object(bench, "MUSE_COLD_SHA256", hashlib.sha256(b"answer").hexdigest()):
            result = self.exercise("muse", muse_cold_chunk=True)
            self.assertTrue(result["passed"])
            self.assertTrue(result["cold_reference_match"])
            self.assertEqual(result["reference"], "muse-q4_k_s-v6-128")
            self.assertEqual(result["ssd"], "verified")
            self.assertEqual([r["cached_tokens"] for r in result["trials"]], [0] + [126976] * 5)
            self.assertEqual([r["prefill_tokens"] for r in result["trials"]], [131072] + [4096] * 5)
            for request in self.requests:
                self.assertEqual((request["temperature"], request["max_tokens"], request["ignore_eos"]),
                                 (0, 128, True))
            for fault in ("ram", "ssd"):
                with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "Cached completion differs"):
                    self.exercise("muse", muse_cold_chunk=True, fault=fault)

    def test_muse_cold_chunk_rejects_consistently_wrong_answer(self):
        self.assertEqual(bench.MUSE_COLD_SHA256,
                         "839940d63c1c29d7d21623362aab380b01ebc2afdc021ae9d4b6d28ea8de56b7")
        with self.assertRaisesRegex(ValueError, "original cold answer"):
            self.exercise("muse", muse_cold_chunk=True, ssd=False)
        result = json.loads(self.output.getvalue())
        self.assertEqual(result["distinct_answers"], 1)
        self.assertFalse(result["cold_reference_match"])
        self.assertFalse(result["passed"])

    def test_muse_cold_chunk_guards(self):
        for family in ("nano", "qwen4"):
            with self.subTest(family=family), patch.object(bench.client, "call") as call:
                with self.assertRaisesRegex(ValueError, "requires Muse"):
                    bench.run(family, "test", muse_cold_chunk=True)
                call.assert_not_called()
        for fault, reason in (("auto", "full verification"), ("fp8", "BF16"),
                              ("target name", "Q4_K_S v6"), ("target hash", "Q4_K_S v6"),
                              ("changed name", "Q4_K_S v6"), ("other context", "524288"),
                              ("old prefix", "token counts"), ("reported prefix", "matched prefix"),
                              ("reuse count", "prefix reuse"), ("disk count", "SSD token count")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                self.exercise("muse", muse_cold_chunk=True, fault=fault)

    def test_qwen_cold_chunk_replays_and_checks_reference(self):
        with patch.object(bench, "QWEN_COLD_SHA256", hashlib.sha256(b"answer").hexdigest()):
            result = self.exercise("qwen4", cold_chunk=True)
            self.assertTrue(result["passed"])
            self.assertTrue(result["cold_reference_match"])
            self.assertEqual(result["ssd"], "verified")
            self.assertEqual([r["cached_tokens"] for r in result["trials"]], [0] + [126976] * 5)
            self.assertEqual([r["prefill_tokens"] for r in result["trials"]], [131072] + [4096] * 5)
            with self.assertRaisesRegex(ValueError, "Cached completion differs"):
                self.exercise("qwen4", cold_chunk=True, fault="ssd")

    def test_qwen_cold_chunk_rejects_consistently_wrong_answer(self):
        with self.assertRaisesRegex(ValueError, "original cold answer"):
            self.exercise("qwen4", cold_chunk=True, ssd=False)
        result = json.loads(self.output.getvalue())
        self.assertEqual(result["distinct_answers"], 1)
        self.assertFalse(result["cold_reference_match"])
        self.assertFalse(result["passed"])

    def test_complete_qwen_program_uses_its_own_reference(self):
        with patch.object(bench, "QWEN_PROGRAM_SHA256", hashlib.sha256(b"answer").hexdigest()):
            result = self.exercise("qwen4", program=True)
            self.assertTrue(result["passed"])
            self.assertEqual(result["reference"], "qwen4-program")
            self.assertEqual([r["output_tokens"] for r in result["trials"]], [1509] * 6)
            for request in self.requests:
                self.assertEqual(request["max_tokens"], 4096)
                self.assertFalse(request["ignore_eos"])
                self.assertEqual(request["stop"], ["```"])
            with self.assertRaisesRegex(ValueError, "stop reason"):
                self.exercise("qwen4", program=True, fault="cut")
            with self.assertRaisesRegex(ValueError, "Cached completion differs"):
                self.exercise("qwen4", program=True, fault="ssd")
        with self.assertRaisesRegex(ValueError, "original cold answer"):
            self.exercise("qwen4", program=True)

    def test_qwen_cold_chunk_guards(self):
        for family in ("nano", "muse"):
            with self.subTest(family=family), patch.object(bench.client, "call") as call:
                with self.assertRaisesRegex(ValueError, "requires Qwen4"):
                    bench.run(family, "test", qwen_cold_chunk=True)
                call.assert_not_called()
        for fault, reason in (("auto", "full verification"), ("int8", "exact cached states"),
                              ("old prefix", "token counts"), ("reported prefix", "matched prefix"),
                              ("reuse count", "prefix reuse"), ("disk count", "SSD token count")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                self.exercise("qwen4", cold_chunk=True, fault=fault)

    def test_one_byte_change_in_any_replay_fails(self):
        for fault in ("ram", "ssd"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "differs"):
                self.exercise("qwen4", fault=fault)
            self.assertEqual(json.loads(self.output.getvalue())["distinct_answers"], 2)

    def test_unconfirmed_replays_fail(self):
        for fault, reason in (("no read", "SSD restore"), ("wrong source", "disk reuse"),
                              ("lost", "Lost"), ("traffic", "token counts"),
                              ("settings", "Settings changed"), ("no restart", "fresh process")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                self.exercise("qwen4", fault=fault)

    def test_coverage_and_fresh_salt(self):
        self.assertEqual(self.exercise("muse", ssd=False)["ssd"], "untested")
        salt = self.requests[0]["cache_salt"]
        self.exercise("muse", ssd=False)
        self.assertNotEqual(salt, self.requests[0]["cache_salt"])
        with patch.object(bench.client, "call") as call:
            with self.assertRaisesRegex(ValueError, "in-process"):
                bench.run("nano", "test", ssd=True)
            call.assert_not_called()
