"""Repair a misplaced recognized word ending against a bounded source-audio window."""

from dataclasses import replace
import gc
import os
from pathlib import Path

from local_evidence import cache_path, cached_json, clean, file_state, save
from subtitle_language.linebreak_engine import is_inside_word, visual_char_len


def _prefer_fp32(torch):
    """AVX2 lacks native BF16 math. Only expand the weights with ample free RAM."""
    try:
        import psutil
        return (torch.backends.cpu.get_cpu_capability() == 'AVX2'
                and psutil.virtual_memory().available >= 6 * 1024**3)
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


class SourceAligner:
    def __init__(self, job):
        self.job = job
        self.model_path = Path(job['model_root']) / 'asr' / 'models' / 'Qwen3-ForcedAligner-0.6B' if job.get('model_root') else None
        self.model = None
        self.fp32 = None

    def align(self, row, text, start, end):
        if self.model_path is None or not isinstance(row.get('wav'), (Path, str)):
            return ()
        model_files = ('config.json', 'model.safetensors', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
        model_id = [file_state(self.model_path / name) for name in model_files]
        source_id = row.get('hash') or (str(row['wav']), file_state(row['wav']))
        identity = [source_id, model_id, text, start, end]
        # Keep existing validated window results reusable without importing Torch.
        # A new FP32 result gets its own key, never overwriting BF16 evidence.
        caches = {}
        for fp32, namespace in ((False, 'subtitle-realignment-v1'), (True, 'subtitle-realignment-fp32-v1')):
            caches[fp32] = cache_path(self.job, namespace, identity)
            cached = cached_json(caches[fp32])
            if cached is not None:
                return cached

        import soundfile as sf
        import torch
        from qwen_asr import Qwen3ForcedAligner

        with sf.SoundFile(row['wav']) as stream:
            rate = stream.samplerate
            first, last = round(start * rate), min(len(stream), round(end * rate))
            if not 0 <= first < last:
                return ()
            stream.seek(first)
            pcm = stream.read(last - first, dtype='float32', always_2d=True).mean(axis=1)
        if self.model is None:
            torch.set_num_threads(min(6, os.cpu_count() or 4))
            self.fp32 = _prefer_fp32(torch)
        while True:
            try:
                if self.model is None:
                    self.model = Qwen3ForcedAligner.from_pretrained(
                        str(self.model_path), device_map='cpu', dtype=torch.float32 if self.fp32 else torch.bfloat16,
                        attn_implementation='sdpa', local_files_only=True)
                with torch.inference_mode():
                    result = self.model.align(audio=(pcm, rate), text=text, language='Chinese')[0]
                break
            except (RuntimeError, MemoryError):
                if not self.fp32:
                    raise
                self.model = None
                self.fp32 = False
            gc.collect()
        aligned = [[char, round(first / rate + word.start_time, 4), round(first / rate + word.end_time, 4)]
                   for word in result.items for char in clean(word.text)]
        cache = caches[self.fp32]
        if cache:
            save(cache, aligned)
        return aligned


def _near_island(anchor, islands):
    return next((span for span in islands if span[0] < anchor.end and span[1] >= anchor.end - .10), None)


def _has_voice(start, end, islands):
    return end > start and any(min(end, right) - max(start, left) >= min(.04, (end - start) / 2)
                               for left, right in islands)


def _accept(aligned, text, prefix_length, onset, anchor_end, window_end, islands):
    if ''.join(char for char, _, _ in aligned) != clean(text) or not aligned:
        return False
    if any(start > end or (i and aligned[i - 1][2] > start + .001 and aligned[i - 1][1:3] != [start, end])
           for i, (_, start, end) in enumerate(aligned)):
        return False
    suffix = aligned[prefix_length:]
    first, last = suffix[0][1], suffix[-1][2]
    return (abs(aligned[0][1] - onset) <= .27 and abs(first - anchor_end) <= .40
            and all(end > start for _, start, end in suffix) and last - first <= min(.9, .42 * len(suffix))
            and last <= window_end - .025 and _has_voice(first, last, islands))


def repair_word_ending(chars, row, bounds, islands, terms, aligner):
    if len(chars) < 4:
        return chars, None
    text = ''.join(char.text for char in chars)
    # The recognized suffix is already present. Only re-time a word split by an
    # implausibly long interval and with no matching speech at its delayed location.
    pending = None
    for split in range(max(3, len(chars) - 3), len(chars)):
        anchor = chars[split - 1]
        tail = chars[split:]
        if (anchor.end <= anchor.start or tail[0].start - anchor.end < .90
                or not is_inside_word(text, split, terms, 12)
                or visual_char_len(text[split:]) > 3
                or any(_has_voice(char.start, char.end, islands) for char in tail)):
            continue
        lower, upper = bounds
        island = _near_island(anchor, islands)
        if not island:
            continue
        first = split - 1
        while first and (chars[first].start - chars[first - 1].end <= .24
                         and chars[first - 1].start >= anchor.end - 2.8):
            first -= 1
        if split - first < 3:
            continue
        onset = chars[first].start
        previous = chars[first - 1].end if first else lower
        prefix = split - first
        local_text = ''.join(char.text for char in chars[first:])
        ceiling = min(upper, tail[0].start - .20, anchor.end + .72)
        windows = [(round(max(lower, previous, onset - lead), 4), round(min(ceiling, island[1] + pad), 4))
                   for lead, pad in ((.30, .16), (.22, .09))]
        evidence = {'text': ''.join(char.text for char in tail), 'before': [tail[0].start, tail[-1].end],
                    'windows': windows}
        pending = {**evidence, 'status': 'review'}
        if windows[0] == windows[1] or min(end - start for start, end in windows) < .48:
            continue
        aligned = []
        for start, end in windows:
            result = aligner.align(row, local_text, start, end)
            if not _accept(result, local_text, prefix, onset, anchor.end, end, islands):
                break
            aligned.append(result)
        if len(aligned) != 2:
            continue
        if max(abs(a[k] - b[k]) for a, b in zip(*aligned, strict=True) for k in (1, 2)) > .18:
            continue
        revised = aligned[0]
        changed = [replace(char, start=start, end=end)
                   for char, (_, start, end) in zip(chars[first:], revised, strict=True)]
        evidence.update(after=[changed[prefix].start, changed[-1].end], status='realigned')
        return [*chars[:first], *changed], evidence
    return chars, pending
