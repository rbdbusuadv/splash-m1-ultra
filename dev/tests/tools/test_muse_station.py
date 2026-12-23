import io
import json
import unittest
from unittest.mock import patch

from dev.benchmarks import muse_station as muse
from dev.benchmarks import station_client


class MuseStationTests(unittest.TestCase):
    def test_inputs_and_boundaries(self):
        suffix = list(muse.INSTRUCTION_IDS)
        self.assertEqual(len(suffix), 24)
        _, longest, _ = muse.prompt(128)
        for size, records in ((8, 371), (16, 743), (128, 5741)):
            with self.subTest(size=size):
                text, ids, encoded = muse.prompt(size)
                self.assertEqual(len(ids), size * 1024)
                self.assertEqual(json.loads(encoded), ids)
                self.assertEqual(ids[:-24], longest[:size * 1024 - 24])
                self.assertEqual(ids[-24:], suffix)
                self.assertTrue(text.endswith(muse.INSTRUCTION.encode()))
                self.assertEqual(text.count(b"in the afternoon.\n"), records)

    def test_offline_defaults_match_the_published_128k_prompt(self):
        raw, ids, encoded = muse.prompt()
        self.assertEqual(len(ids), 131072)
        self.assertEqual((raw, ids, encoded), muse.prompt(128))
        for flag, expected in (("--ids", encoded), ("--text", raw)):
            with self.subTest(flag=flag), patch("sys.argv", ["bench", flag]), patch("sys.stdout") as out:
                muse.main()
                out.buffer.write.assert_called_once_with(expected)
        with patch("sys.argv", ["bench"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            muse.main()
            self.assertEqual(len(out.getvalue().splitlines()), 1)
            self.assertIn("128K verified  tokens=131072", out.getvalue())

    def test_wrong_size(self):
        with self.assertRaises(ValueError):
            muse.prompt(32)

    def test_model_name_and_context(self):
        with self.assertRaisesRegex(ValueError, "Glimmer"):
            muse.check_settings({"ready": True, "memory_plan": {"model": {"model_name": "other"}}}, 8)
        model = {"model_name": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"}
        state = {"ready": True, "memory_plan": {"model": model}, "maximum_context_tokens": 9216}
        with self.assertRaisesRegex(ValueError, "1,024"):
            muse.check_settings(state, 128)

    def test_one_uncached_request_per_invocation(self):
        with patch.object(muse, "check_settings"), patch.object(station_client, "call"), patch.object(
            station_client, "measure", return_value={}
        ) as measure, patch("builtins.print"):
            muse.run("test", "muse", 8)
            muse.run("test", "muse", 8)
        a, b = measure.call_args_list
        self.assertFalse(a.args[2])
        request = a.args[1]
        self.assertEqual(request["prompt"], muse.prompt(8)[1])
        self.assertNotEqual(request["cache_salt"], b.args[1]["cache_salt"])
        self.assertEqual((request["max_tokens"], request["temperature"], request["ignore_eos"]),
                         (128, 0, True))
