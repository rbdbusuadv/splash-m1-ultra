import io
import json
import unittest
from unittest.mock import patch

from dev.benchmarks import muse_station as muse
from dev.benchmarks import nano_station as nano


class NanoStationTests(unittest.TestCase):
    def test_station_text_and_tekken_ids(self):
        raw, ids, encoded = nano.prompt()
        self.assertEqual(len(ids), 131072)
        self.assertEqual(json.loads(encoded), ids)
        self.assertEqual(raw.count(b"in the afternoon.\n"), 5741)
        self.assertTrue(raw.endswith(b"Report 5741:" + nano.INSTRUCTION.encode()))
        self.assertEqual(ids[-29:-24], [17833, 1032, 1053, 38609, 1058])
        self.assertEqual(ids[-24:], list(nano.INSTRUCTION_IDS))
        self.assertGreaterEqual(min(ids), 1000)
        muse_text, muse_ids, _ = muse.prompt(128)
        self.assertEqual(raw, muse_text)
        self.assertNotEqual(ids, muse_ids)

    def test_four_digit_indices_keep_zeroes(self):
        for index, expected in (
            (999, [6076]),
            (1000, [1049, 1860]),
            (1001, [1049, 4076]),
            (1010, [1049, 4241]),
            (4567, [1052, 28299]),
        ):
            with self.subTest(index=index):
                self.assertEqual(nano.report_number(index), expected)

    def test_offline_exports(self):
        raw, _, encoded = nano.prompt()
        for flag, expected in (("--ids", encoded), ("--text", raw)):
            with self.subTest(flag=flag), patch("sys.argv", ["bench", flag]), patch("sys.stdout") as out:
                nano.main()
                out.buffer.write.assert_called_once_with(expected)
        with patch("sys.argv", ["bench"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            nano.main()
            self.assertIn("128K verified  tokens=131072", out.getvalue())
            self.assertIn(nano.IDS_SHA256, out.getvalue())
            self.assertIn(nano.TEXT_SHA256, out.getvalue())

    def test_changed_token_or_text_is_rejected(self):
        with patch.object(nano, "INSTRUCTION_IDS", nano.INSTRUCTION_IDS[::-1]):
            with self.assertRaisesRegex(ValueError, "IDs changed"):
                nano.prompt()
        with patch.object(nano, "INSTRUCTION", "changed"):
            with self.assertRaisesRegex(ValueError, "text changed"):
                nano.prompt()


class NanoMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "instance": {"model": "Mistral-5-Nano-Unbound"},
            "ready": True, "weights": {"released": False, "restoring": False},
            "maximum_context_tokens": 262144, "ane_ffn": {"state": "off"},
            "gpu_share": {"percent": 100, "paused_ms": 0}, "disk": {"limit_bytes": 0},
            "thermal_state": "nominal", "memory_pressure": "normal",
            "active_requests": [], "admission": {"waiting": 0},
            "metrics": {"metal_failures": 0, "capacity_failures": 0, "drafted_tokens": 0},
            "memory_actual": {"peak_bytes": 2**30},
        }
        self.reply = {
            "choices": [{"finish_reason": "length", "text": "sample"}],
            "usage": {"prompt_tokens": 131072, "completion_tokens": 128,
                      "prompt_tokens_details": {"cached_tokens": 0, "prefix_tokens": 0}},
            "timings": {"prompt_n": 131072, "predicted_n": 128, "cache_n": 0,
                        "prompt_per_second": 500, "predicted_per_second": 40},
            "metrics": {"cache": {"status": "miss", "matched_tokens": 0, "deduplicated_tokens": 0},
                        "request_latency": {"ttft_ms": 262144}},
        }

    def replay(self, extra_inputs=0):
        def state(count, outputs):
            metrics = dict(self.state["metrics"], prefill_input_tokens=count,
                           decode_output_tokens=outputs)
            cache = {"prompt_tokens": count, "replay_state_publication_failures": int(outputs > 1)}
            return dict(self.state, cache=cache, metrics=metrics)

        responses = [
            state(0, 0), {"usage": {"completion_tokens": 1}}, state(3, 1), self.reply,
            state(131075 + extra_inputs, 129),
        ]
        with patch.object(nano.client(), "call", side_effect=responses) as call, \
                patch.object(nano.time, "sleep") as wait:
            result = nano.run("test", "sample", nano.prompt()[1])
            wait.assert_called_once_with(3)
        return result, [a.args[2] for a in call.call_args_list if a.args[1] == "/v1/completions"]

    def test_direct_decode_and_fresh_salts(self):
        result, (warmup, trial) = self.replay()
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (131072, 128))
        self.assertEqual((result["accepted"], result["proposed"], result["cycles"]), (0, 0, 0))
        self.assertEqual(result["replay_state_publication_failures"], 1)
        self.assertEqual(warmup["prompt"], [1010, 1327, 1010])
        self.assertEqual(warmup["max_tokens"], 1)
        self.assertEqual(trial["prompt"], nano.prompt()[1])
        self.assertNotEqual(warmup["cache_salt"], trial["cache_salt"])
        self.assertEqual((trial["temperature"], trial["ignore_eos"], trial["max_tokens"]),
                         (0, True, 128))

    def test_extra_traffic(self):
        with self.assertRaisesRegex(ValueError, "Unexpected traffic"):
            self.replay(extra_inputs=1)

    def test_invalid_measurements(self):
        for container, changed in (
            (self.state["instance"], {"model": "other"}),
            (self.state["weights"], {"released": True}),
            (self.state, {"thermal_state": "fair"}),
            (self.state, {"active_requests": [{}]}),
            (self.state["gpu_share"], {"paused_ms": 1}),
            (self.state["metrics"], {"drafted_tokens": 1}),
            (self.state, {"maximum_context_tokens": 131072}),
            (self.reply["metrics"]["cache"], {"status": "hit"}),
            (self.reply["metrics"], {"speculation": {"drafted_tokens": 10}}),
            (self.reply["usage"], {"prompt_tokens": 131071}),
            (self.reply["timings"], {"predicted_n": 127}),
        ):
            with self.subTest(change=changed), patch.dict(container, changed):
                with self.assertRaises(ValueError):
                    self.replay()
