"""No real server or user media. Exercise the complete local request and process boundaries."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT)]
import local_evidence as le
import local_inference
import model_policy
import score_speech
from native.state import CancelledError


def job(root):
    profile = json.loads((ROOT / "模型实验/qwen4-profile.json").read_text("utf-8-sig"))
    base = root / "autoedit/qwen4"
    for key in ("server", "model", "projection"):
        profile[key] = str(base / profile[key])
    arguments = profile["arguments"]
    arguments[arguments.index("--ple")+1] = "../models/" + model_policy._SHARD
    return model_policy.configure_job(dict(analysis_mode="thorough", model_root=str(base.parent), model_profile=profile))


class HostLifetime(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.job = job(self.root)
        self.enterContext(patch.dict(os.environ, {"XIAOZHI_AUTOEDIT_DEVICE": ""}))

    def test_isolate_only_bundled_editing_and_no_cpu(self):
        self.assertTrue(callable(score_speech.edit_options(self.job, self.root)["transcriber"]))
        for changes in ({"model_profile": None}, {"model_profile_file": "custom.json"}, {"_planning_cpu": True}):
            self.assertFalse(score_speech.edit_options(dict(self.job, **changes), self.root))
        with patch.dict(os.environ, {"XIAOZHI_AUTOEDIT_DEVICE": "cpu"}):
            self.assertFalse(score_speech.edit_options(self.job, self.root))

    def test_complete_evidence_skips_process_repeated_sources_share_one_request(self):
        row = {"cache":self.root,"duration":6,"wav":self.root / "source.wav","path":"test"}
        rows = [dict(row),dict(row)]
        with (patch.object(le, "_speech_models", return_value=[("v1",1)]),
              patch.object(le, "_speech_units", return_value=[["字", 1, 2]]) as read,
              patch.object(score_speech, "_run") as run):
            le.speech(rows, self.root, **score_speech.edit_options(self.job, self.root))
            run.assert_not_called()
            read.side_effect = [None,[["时", 1, 1.2]]]
            le.speech(rows, self.root, **score_speech.edit_options(self.job, self.root))
            run.assert_called_once()
        self.assertEqual(len(run.call_args.args[2]),1)
        self.assertEqual(rows[0]["units"], [["时",1,1.2]])
        self.assertEqual(rows[1]["units"], rows[0]["units"])

    def test_speech_failure_rechecks_receipts_and_never_swallows_cancel(self):
        rows = [{"cache": self.root, "wav": self.root / "source.wav"}]
        call = score_speech.isolated(self.job, self.root)
        with (patch.object(le,"_speech_models",return_value=[("model",1)]) as models,
              patch.object(le,"speech") as old,
              patch.object(score_speech,"_run",side_effect=CancelledError()) as run):
            with self.assertRaises(CancelledError):
                call(rows,self.root)
            old.assert_not_called()
            run.side_effect = OSError("拒绝启动")
            call(rows,self.root)
            old.assert_called_once()
            old.reset_mock()
            run.side_effect = None
            models.side_effect = [[("model",1)], [("model",2)]]
            call(rows,self.root)
            old.assert_called_once()
            self.assertNotIn("units",rows[0])

    def test_cpu_placement_only_changes_managed_host_no_context_loss(self):
        requested, captured = deepcopy(self.job), []
        @contextmanager
        def server(root, work, cuda, profile, cache_root, arguments):
            captured.append((cuda,profile,list(arguments)))
            yield lambda *_: {"choices":[{"finish_reason":"stop","message":{"content":"OK"}}]}
        with (patch.object(le,"_vision_process",server), patch.object(le,"_gpu_memory_mib") as probe):
            for target in [self.job,dict(self.job,model_profile_file="custom")]:
                with le.task_model(target,self.root,False) as send:
                    send("/v1/chat/completions",dict(max_tokens=10,messages=[]))
            probe.assert_not_called()
        self.assertEqual(self.job,requested)
        args=captured[0][-1]
        for opt,value in [("--device","none"),("--gpu-layers","0"),("--moe-cache-mib","0"),
                          ("--ctx-size","32768"),("--cache-type-k","q8_0"),("--cache-type-v","q8_0"),
                          ("--image-max-tokens","768"),("--reasoning-budget","1280")]:
            self.assertEqual(args.count(opt),1)
            self.assertEqual(args[args.index(opt)+1],value)
        self.assertIn("--no-mmproj-offload",args)
        self.assertIn("--no-kv-offload",args)
        self.assertEqual(captured[1][-1],requested["model_profile"]["arguments"])

    def test_one_server_per_batch_and_cpu_retry_disposed_on_error_or_success(self):
        import run_job, planner
        example=dict(self.job,episode="8",_selected_templates={"tail_has_audio":False})
        pool=le.ModelPool(self.root)
        example["_model_pool"]=pool
        def plan(config,*args,**kwargs):
            if not config.get("_planning_cpu"):
                raise RuntimeError("试验")
            self.assertIs(config["_model_pool"],pool)
            pool.key=("model",False)
            pool.context=Mock()
            pool.context.__exit__=Mock()
            if trial=="error":
                raise RuntimeError("CPU重试失败")
            return {"segments":[]}
        with patch.object(planner,"plan",side_effect=plan):
            for trial in ("error","complete"):
                with self.assertRaises((RuntimeError,ValueError)):
                    run_job.prepare(example,self.root)
                self.assertIsNone(pool.context)
                self.assertIsNone(pool.key)
                self.assertTrue(le.model_can_use_gpu(example))


if __name__ == "__main__":
    unittest.main()
