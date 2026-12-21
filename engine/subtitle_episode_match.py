"""Identify a script episode using ordered dialogue unique to that episode."""
from collections import Counter, defaultdict
from pathlib import Path

from native.state import check
from planner import dialogue_from_lines, episode_headings, script_lines
from subtitle_proofread import normal


class EpisodeIndex:
    def __init__(self, script):
        lines = script_lines(Path(script))
        headings = episode_headings(lines)
        check(headings, '请使用带有“第几集”或 EP 分集标题的剧本。')
        counts = Counter(ep for _, ep in headings)
        self.lines = []
        self.grams = defaultdict(set)
        for i, (start, ep) in enumerate(headings):
            end = headings[i+1][0] if i+1 < len(headings) else len(lines)
            try:
                dialogue = dialogue_from_lines(lines[start+1:end])
            except ValueError:  # A non-dialogue episode supplies no caption anchors.
                continue
            for row in dialogue:
                text = normal(row['text'])
                index = len(self.lines)
                # Repeated headings remain competitors, never an automatic target.
                self.lines.append((str(ep) if counts[ep] == 1 else '',text))
                for pos in range(len(text)-3):
                    self.grams[text[pos:pos+4]].add(index)

    def match(self, captions):
        evidence = defaultdict(list)
        matches = {}
        for caption in captions:
            text = normal(caption)
            if len(text) < 4:
                continue
            if text not in matches:
                pool = self.grams.get(text[:4],set()) & self.grams.get(text[-4:],set())
                matches[text] = [n for n in pool if text in self.lines[n][1]]
            hits = matches[text]
            if len(hits) == 1:
                ep = self.lines[hits[0]][0]
                if ep: evidence[ep].append((hits[0], text))
        if len(evidence) == 1:
            ep, rows = next(iter(evidence.items()))
            # Check order before grouping: A, B, A is not evidence for A, B.
            ordered = all(a[0] <= b[0] for a, b in zip(rows, rows[1:]))
            distinct = {}
            for index, text in rows:
                if len(text) > len(distinct.get(index, '')):
                    distinct[index] = text
            if ordered and len(distinct) >= 2 and sum(map(len,distinct.values())) >= 10:
                return dict(script_episode=ep,episode_note=f'{len(distinct)} 句对白在剧本中唯一对应第{ep}集。',
                            episode_evidence=list(distinct.values())[:3])
        return dict(script_episode='',episode_note='集号不确定，请按剧本核实后填写。',episode_evidence=[])

    def timeline(self, project, timeline, track=None):
        current = project.GetCurrentTimeline()
        if not current or current.GetUniqueId() != timeline.GetUniqueId():
            check(project.SetCurrentTimeline(timeline), '无法读取指定分集时间线。')
        check(project.GetCurrentTimeline().GetUniqueId() == timeline.GetUniqueId(),'所选时间线已变化。')
        tracks = [track] if type(track) is int else range(1,timeline.GetTrackCount('subtitle')+1)
        cues = []
        for i in tracks:
            if not timeline.GetIsTrackEnabled('subtitle',i): continue
            items = timeline.GetItemListInTrack('subtitle',i) or []
            active = [item.GetName() for item in items if item.GetClipEnabled()]
            if active:
                cues.append(active)
        return self.match(cues[0] if len(cues)==1 else [])
