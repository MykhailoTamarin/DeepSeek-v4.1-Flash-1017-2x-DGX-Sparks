"""Checkpoint pin checks: the 1214 EXL3 v3 default and the earlier 1017 EAQ v1 pin, and (RUN_HF_PIN_CHECK=1) both on the public Hub."""
import json
import os
from pathlib import Path
import re
import unittest
import urllib.request

CONFIG = (Path(__file__).resolve().parent / "config.sh").read_text()
PINS = dict(re.findall(r"(Mia-AiLab/DeepSeek-V4\.1-Flash-(?:1214-EXL3-v3|1017-EXL3-EAQ-v1)-2\.9bpw)\) _rev=([0-9a-f]{40})", CONFIG))


class DefaultCheckpointTest(unittest.TestCase):
    def test_1214_exl3_v3_is_the_default(self):
        self.assertNotIn("EAQ_V1_1", CONFIG)
        self.assertNotIn("v1.1", CONFIG)
        self.assertIn("_default_id=Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw", CONFIG)
        self.assertIn("_default_rev=8aa45ea4118eefed38765e226634c1ea4e34279a", CONFIG)
        self.assertIn("Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) _rev=45ee5d0fd106c94a3d77f721e09cbb2f50e5a16b", CONFIG)
        self.assertIn("deepseek-ai/DeepSeek-V4.1-Flash-1214", CONFIG)
        self.assertIn("deepseek-ai/DeepSeek-V4.1-Flash-1017", CONFIG)


@unittest.skipUnless(os.environ.get("RUN_HF_PIN_CHECK") == "1", "requires public Hugging Face access")
class CheckpointPinTest(unittest.TestCase):
    def test_pins_resolve_with_checkpoint_files(self):
        self.assertEqual(len(PINS), 2)
        for repo, revision in PINS.items():
            url = f"https://huggingface.co/api/models/{repo}/revision/{revision}"
            with urllib.request.urlopen(url, timeout=30) as response:
                metadata = json.loads(response.read(16 * 1024 * 1024))
            self.assertEqual(metadata["sha"], revision)
            names = {item["rfilename"] for item in metadata["siblings"]}
            self.assertTrue({"config.json", "tokenizer_config.json", "model.safetensors.index.json"} <= names)
            shards = 41 if "1214-EXL3-v3" in repo else 39
            self.assertEqual(len([name for name in names if re.fullmatch(r"model-\d{5}-of-000" + str(shards) + r"\.safetensors", name)]), shards)


if __name__ == "__main__":
    unittest.main()
