"""Offline storage checks with an isolated path and synthetic API keys."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import model_api


class ModelCredentialTests(unittest.TestCase):
    def test_windows_protected_key_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(model_api, "APP", Path(temp)):
            options = dict(enabled=True, protocol="responses", baseUrl="https://api.openai.com/v1",
                           model="demo", apiKey="demo" * 8)
            self.assertIsNone(model_api.active_profile(temp))
            model_api.save(temp, options)
            status = model_api.status(temp)
            self.assertTrue(status["hasKey"])
            self.assertTrue(status["enabled"])
            profile = model_api.active_profile(temp)
            self.assertEqual(model_api.credential(profile), options["apiKey"])
            self.assertNotIn("apiKey", status)
            self.assertNotIn("protected", status)
            self.assertNotIn(options["apiKey"], json.dumps([status, profile]))
            path, = [p for p in Path(temp).rglob("*") if p.is_file()]
            self.assertNotIn(options["apiKey"].encode(), path.read_bytes())
            with self.assertRaises(ValueError):
                model_api.save(temp, dict(options, apiKey="", baseUrl="https://elsewhere.invalid/v1"))
            with self.assertRaises(ValueError):
                model_api.save(temp, dict(options, apiKey="", protocol="anthropic"))
            with self.assertRaises(ValueError):
                model_api.credential(dict(profile, endpoint="https://elsewhere.invalid/v1/responses"))
            model_api.save(temp, dict(options, model="another", apiKey=""))
            self.assertEqual(model_api.credential(model_api.active_profile(temp)), options["apiKey"])
            model_api.save(temp, dict(enabled=False))
            self.assertIsNone(model_api.active_profile(temp))
            self.assertTrue(model_api.status(temp)["hasKey"])
            with self.assertRaises(ValueError):
                model_api.credential(profile)
            model_api.save(temp, dict(options, apiKey="replacement-key"))
            self.assertEqual(model_api.credential(profile), "replacement-key")
            data = json.loads(path.read_bytes())
            data["baseUrl"] = "https://elsewhere.invalid/v1"
            path.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                model_api.active_profile(temp)
            model_api.save(temp, dict(enabled=False, clearKey=True))
            self.assertFalse(model_api.status(temp)["hasKey"])
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
