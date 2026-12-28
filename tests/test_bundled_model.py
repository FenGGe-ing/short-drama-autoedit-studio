import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edit_job import build_job


class BundledModelTests(unittest.TestCase):
    def test_new_job_loads_the_portable_profile_and_honors_a_user_override(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            installation = root/'便携目录 v0.2.0'
            portable = installation/'autoedit/qwen4'
            media = root/'分集素材'
            job_dir = root/'工作目录'
            script = root/'剧本.txt'
            for path in (job_dir, media, installation/'runtime', portable/'runtime', portable/'models'):
                path.mkdir(parents=True)
            for path in (script, media/'1-1-1.mp4', installation/'runtime/ffmpeg.exe',
                         installation/'runtime/ffprobe.exe', portable/'runtime/llama-server.exe',
                         portable/'models/main.gguf', portable/'models/vision.gguf', portable/'models/shard.gguf'):
                if path.is_relative_to(portable):
                    path.write_bytes(b'fixture')
                else:
                    path.touch()
            settings = dict(installation=str(installation), script=str(script), media_root=str(media),
                            episode_selection='1', cache_root=str(root/'缓存'), plan_only=True)
            config = dict(label='包内 Qwen4', server='runtime/llama-server.exe', model='models/main.gguf',
                          projection='models/vision.gguf', arguments=['--ple', '../models/shard.gguf'])
            (portable/'profile.json').write_text(json.dumps(config), encoding='utf-8')
            job = build_job(settings, job_dir)
            profile = job['model_profile']
            self.assertEqual('包内 Qwen4', profile['label'])
            server = Path(profile['server'])
            self.assertEqual(portable/'runtime/llama-server.exe', server)
            self.assertEqual(portable/'models/shard.gguf', (server.parent/profile['arguments'][1]).resolve())
            alternative = portable/'other.json'
            alternative.write_text(json.dumps(dict(config, label='指定模型')), encoding='utf-8')
            selected = build_job(dict(settings, model_profile_file=str(alternative)), job_dir)
            self.assertEqual('指定模型', selected['model_profile']['label'])
