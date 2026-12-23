import json
import unittest
from unittest.mock import patch

from dev.benchmarks import qwen4_128k as bench
from dev.benchmarks import station_client as client


class StationBenchmarkTests(unittest.TestCase):
    def test_exact_prompt(self):
        text, ids, encoded = bench.prompt()
        self.assertEqual(ids, json.loads(encoded))
        self.assertEqual(len(ids), 131072)
        self.assertEqual(len(bench.INSTRUCTION_IDS), 26)
        self.assertEqual(text.count(b"in the afternoon.\n"), 4324)
        self.assertTrue(text.endswith(
            b"Report 4324: station 64 recorded 578 units in the morning and 134 units"
            + bench.INSTRUCTION.encode()
        ))
        self.assertEqual(ids[-26:], bench.INSTRUCTION_IDS)

    def test_offline_is_default(self):
        with patch.object(client, "call") as call, patch("sys.argv", ["bench"]), patch("builtins.print"):
            bench.main()
            call.assert_not_called()

    def test_fresh_salts_and_separate_follow_up(self):
        sent = []

        def capture(url, request, warm, validate, model):
            sent.append((request.copy(), warm))
            return {}

        with patch.object(bench, "check_settings"), patch.object(
            client, "call", return_value={"cache": {"prompt_tokens": 0}}
        ), patch.object(client, "measure", capture), patch("builtins.print"), patch(
            "sys.argv", ["bench", "--run", "test", "--follow-up"]
        ):
            bench.main()
            bench.main()
        (first, cold), (follow, warm), (second, _), _ = sent
        self.assertFalse(cold)
        self.assertTrue(warm)
        self.assertEqual(first["prompt"], second["prompt"])
        self.assertEqual(first["prompt"] + bench.FOLLOW_IDS, follow["prompt"])
        self.assertEqual(first["cache_salt"], follow["cache_salt"])
        self.assertNotEqual(first["cache_salt"], second["cache_salt"])
        self.assertEqual((first["max_tokens"], first["temperature"], first["ignore_eos"]),
                         (128, 0, True))

    def test_reused_prompt_is_refused(self):
        with patch.object(bench, "check_settings"), patch.object(
            client, "call", return_value={"cache": {"prompt_tokens": 131072}}
        ), patch.object(client, "measure") as measure, patch("sys.argv", ["bench", "--run", "test"]):
            with self.assertRaisesRegex(ValueError, "fresh benchmark"):
                bench.main()
            measure.assert_not_called()

    def test_no_remote_requests(self):
        with self.assertRaises(ValueError):
            client.connection("http://example.invalid:1234")
