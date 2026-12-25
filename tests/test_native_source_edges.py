"""Mixed-rate Resolve source clocks. No SDK connection, save, render or import."""
from pathlib import Path
import json
import sys
import unittest

ENGINE = Path(__file__).resolve().parents[1] / "engine"
sys.path[:0] = [str(ENGINE), str(ENGINE / "resolve_components/scripts")]
import resolve_edit as redit
import audio_normalization
from native_media_preflight import _source_facts
from native import clips, timeline


def make_row(first=73, stop=649, duration=600, fps=24, kind="video", at=1759, path="scene.mp4"):
    return dict(kind=kind, track=1, at=at, duration=duration, path=path, source_fps=fps,
                **{"in": first, "out": stop})


class SourceMedia:
    def __init__(self, row, origin=0, high=None):
        out = row["out"] if high is None else high
        self.properties = {"Start": str(origin), "End": str(out - 1), "Frames": str(out - origin),
                           "File Path": row["path"], "Type": "Video", "FPS": str(row["source_fps"])}

    def GetClipProperty(self, key=None):
        return self.properties if key is None else self.properties.get(key)

    def facts(self):
        return _source_facts(self.properties)


class SourceItem:
    def __init__(self, row, media, begin, end):
        self.row, self.media = row, media
        self.begin, self.end = begin, end
        self.offset, self.length = row["at"], row["duration"]
        self.seconds = row["in"] / row["source_fps"]
        self.speed = dict(Percentage=100, Reverse=False)
        self.enabled = True

    def GetMediaPoolItem(self): return self.media
    def GetSourceStartFrame(self): return self.begin
    def GetSourceEndFrame(self): return self.end
    def GetSourceStartTime(self): return self.seconds
    def GetStart(self): return 90000 + self.offset
    def GetEnd(self): return self.GetStart() + self.length
    def GetClipEnabled(self): return self.enabled
    def GetSpeed(self): return self.speed


class SourceTimeline:
    def __init__(self, *items):
        self.items, self.deleted, self.fps = list(items), [], "25.000"
    def GetTrackCount(self, kind): return 1
    def GetIsTrackEnabled(self, kind, track): return True
    def GetStartFrame(self): return 90000
    def GetSettings(self): return {"timelineFrameRate": self.fps}
    def GetItemListInTrack(self, kind, track):
        return [x for x in self.items if (x.row["kind"], x.row["track"]) == (kind, track)]
    def DeleteClips(self, items, ripple):
        if ripple: raise AssertionError("must not ripple")
        for item in items:
            self.items.remove(item)
            self.deleted.append(item)
        return True


class SourcePool:
    def __init__(self, tl, *responses):
        self.tl, self.responses, self.requests = tl, iter(responses), []
    def AppendToTimeline(self, infos):
        self.requests.append(dict(infos[0]))
        item = next(self.responses)
        self.tl.items.append(item)
        return [item]


class NativeSourceEdges(unittest.TestCase):
    def setUp(self):
        self.row = make_row()
        self.media = SourceMedia(self.row)
        self.item = SourceItem(self.row, self.media, 72, 649)
        self.tl = SourceTimeline(self.item)

    def measured(self):
        return clips.validate(self.item, self.tl, self.row, self.media.facts())

    def test_exact_mixed_closures_video_and_embedded_audio(self):
        for first, stop, raw, length, fps, at in [(25, 721, 25, 725, 24, 2023),
                                                  (73, 649, 72, 600, 24, 1759),
                                                  (7, 37, 7, 25, 30, 100)]:
            for kind in ("video", "audio"):
                with self.subTest(first=first, kind=kind):
                    r = make_row(first, stop, length, fps, kind, at)
                    media = SourceMedia(r)
                    x = SourceItem(r, media, raw, stop)
                    tl = SourceTimeline()
                    pool = SourcePool(tl, x)
                    for _ in range(2):
                        self.assertIs(clips.append(tl, pool, media, r, media.facts()), x)
                    self.assertEqual(len(pool.requests), 1)
                    self.assertEqual(pool.requests[0]["startFrame"], first)
                    self.assertEqual(pool.requests[0]["endFrame"], stop - 1)
                    proof = clips.validate(x, tl, r, media.facts())
                    self.assertEqual((proof["raw_start"], proof["raw_end"]), (raw, stop))
                    self.assertEqual((proof["start"], proof["end_inclusive"]), (first, stop - 1))
                    self.assertEqual(proof["last_projected_frame"], first + (length - 1) * fps // 25)
                    self.assertEqual(proof["endpoint_convention"], "half_open_mixed_video")
                    self.assertLess(proof["last_projected_frame"], stop)

    def test_short_first_attempt_has_one_bounded_retry(self):
        bad = SourceItem(self.row, self.media, 72, 648)
        bad.length -= 1
        tl = SourceTimeline()
        pool = SourcePool(tl, bad, self.item)
        clips.append(tl, pool, self.media, self.row, self.media.facts())
        self.assertEqual([(x["startFrame"], x["endFrame"]) for x in pool.requests], [(73,648),(73,649)])
        self.assertEqual(tl.deleted, [bad])
        self.assertEqual(tl.items, [self.item])
        with self.assertRaises(RuntimeError):
            redit.checked_rounding_retry_endpoint(pool.requests[-1], self.row, self.media.facts(), 1)

    def test_mixed_eof_cannot_fall_back_to_inclusive_tolerance(self):
        for kind in ("audio", "video"):
            r = make_row(kind=kind)
            for end in (648, 649):
                for field, value in [
                    ("seconds", 3.0), ("seconds", None), ("begin", 74), ("begin", 71),
                    ("speed", dict(Percentage=100, Reverse=True)),
                    ("speed", dict(Percentage=100, FreezeFrame=True)),
                    ("speed", dict(Percentage=100, Reverse=True, FreezeFrame=True)),
                ]:
                    x = SourceItem(r, self.media, 72, end)
                    setattr(x,field,value)
                    with self.subTest(kind=kind,end=end,field=field,value=value), self.assertRaises(RuntimeError):
                        clips.validate(x,SourceTimeline(x),r,self.media.facts())
                x = SourceItem(r, self.media, 72, end)
                with self.assertRaises(RuntimeError):
                    clips.validate(x,SourceTimeline(x),r,dict(self.media.facts(),fps=25))
                with self.assertRaises(RuntimeError):
                    clips.validate(x,SourceTimeline(x),dict(r,planned_source_fps=30),self.media.facts())
            with self.assertRaises(RuntimeError):
                clips.validate(SourceItem(r,self.media,73,647),self.tl,r,self.media.facts())

    def test_either_endpoint_is_bound_at_first_write_and_existing_item(self):
        for initial in (648,649):
            x = SourceItem(self.row,self.media,72,initial)
            tl = SourceTimeline()
            pool = SourcePool(tl,x)
            for _ in range(2):
                evidence = []
                clips.append(tl,pool,self.media,self.row,self.media.facts(),source_edges=evidence)
                proof = evidence[0]["proof"]
                self.assertEqual((proof["raw_start"],proof["raw_end"]), (72,initial))
                self.assertEqual((proof["start"],proof["end_exclusive"]), (73,649))
                timeline.verify_source_edges(tl,evidence)
                self.assertEqual(len(pool.requests),1)
            coverage, = redit.native_video_rows(tl,dict(fps=25,video=[self.row]))
            self.assertEqual((coverage["in"],coverage["out"]), (73,649))
            x.end = 648 if initial==649 else 649
            with self.assertRaisesRegex(RuntimeError,"区间或时间基"):
                timeline.verify_source_edges(tl,evidence)
            x.end = initial
            x.seconds = 3.0
            with self.assertRaises(RuntimeError):
                timeline.verify_source_edges(tl,evidence)
            self.assertIn("read_error",redit.native_video_rows(tl,dict(fps=25,video=[self.row]))[0])

    def test_ordinary_inclusive_windows_still_have_original_semantics(self):
        for first,stop,length,high in [(140,529,405,529), (73,649,600,740)]:
            r = make_row(first,stop,length)
            media = SourceMedia(r,high=high)
            x = SourceItem(r,media,first-1,stop-1)
            x.GetSourceStartTime = None
            proof = clips.validate(x,SourceTimeline(x),r,media.facts())
            self.assertEqual(proof,dict(start=first-1,end_inclusive=stop-1,native_start=0,
                                        native_out=high,endpoint_convention="inclusive_video"))

    def test_ntsc_label_requires_the_independent_measured_clock(self):
        rate = 24000/1001
        r = make_row(1,961,1001,rate)
        for label in ("23.976", str(rate)):
            media = SourceMedia(r)
            media.properties["FPS"] = label
            for end in (960,961):
                x = SourceItem(r,media,0,end)
                proof = clips.validate(x,SourceTimeline(x),r,media.facts())
                self.assertEqual(proof["timeline_duration"],1001)
                x.seconds = 0
                with self.assertRaises(RuntimeError):
                    clips.validate(x,SourceTimeline(x),r,media.facts())
        decimal = dict(r,source_fps=23.976)
        media = SourceMedia(decimal)
        x = SourceItem(decimal,media,1,961)
        with self.assertRaises(RuntimeError):
            clips.validate(x,SourceTimeline(x),decimal,media.facts())

    def test_native_rate_cannot_overwrite_an_independent_picture_or_dialogue_rate(self):
        def spec(fps=24):
            return dict(path=self.row["path"],source_in_s=73/24,source_out_s=649/24,
                        source_fps=fps,record_start_s=0,record_length_frames=600)
        metadata = {clips.file_key(self.row["path"]):self.media.facts()}
        for kind in ("segments","dialogue_segments"):
            for fps in (25, 23.976, -1, float("nan"), "invalid"):
                plan = dict(segments=[spec()],dialogue_segments=[spec()])
                plan[kind][0]["source_fps"] = fps
                with self.subTest(kind=kind,fps=fps), self.assertRaisesRegex(RuntimeError,"计划源帧率"):
                    clips.add_rows(plan,metadata)
        noisy = 1000000/41667
        rows = clips.add_rows(dict(segments=[spec(noisy)],dialogue_segments=[spec(noisy)]),metadata)[0]
        self.assertEqual(len(rows),2)
        for r in rows:
            self.assertEqual((r["planned_source_fps"],r["source_fps"]), (noisy,24))
            x = SourceItem(r,self.media,72,648)
            self.assertTrue(clips.validate(x,self.tl,r,self.media.facts())["mixed_rate_boundary"])
        long = dict(spec(noisy),source_in_s=3000,source_out_s=3024)
        with self.assertRaisesRegex(RuntimeError,"入出帧不同"):
            clips.add_rows(dict(segments=[long]),{k:dict(v,out=80000) for k,v in metadata.items()})

    def test_legacy_synchronous_receipt_keeps_inclusive_raw_end_and_checks_clock(self):
        r = make_row(kind="audio")
        x = SourceItem(r,self.media,72,648)
        self.media.GetUniqueId = lambda: "video"
        x.GetUniqueId = lambda: "sound"
        x.GetProperties = lambda: {"AudioVolumeEnabled":True,"AudioVolume":0}
        tl = SourceTimeline(x)
        plan = dict(fps=25,audio=[r])
        (_,saved), = audio_normalization.native_items(tl,plan)
        self.assertEqual((saved["source_start"],saved["source_end"]), (72,648))
        self.assertEqual(saved["source_endpoint_convention"], "inclusive_video")
        x.seconds = 3.0
        with self.assertRaisesRegex(ValueError,"physical source"):
            audio_normalization.native_items(tl,plan)

    def test_exact_boundary_is_proved_across_rates_not_by_a_duration_tolerance(self):
        from fractions import Fraction
        for fps in (12, 15, 23.976, 24, 25, 29.97, 30, 48, 50, 60, 120):
            for span in range(5, 126):
                actual = Fraction(span*25, 1) / Fraction(str(fps))
                r = make_row(9, 9+span, int(actual), fps)
                media = SourceMedia(r)
                x = SourceItem(r, media, 8, 9+span)
                with self.subTest(fps=fps, span=span):
                    if fps == 25 or actual.denominator != 1:
                        with self.assertRaises(RuntimeError):
                            redit.checked_physical_source_bounds(x, media.facts(), segment=r, timeline_fps=25)
                    else:
                        proof = redit.checked_physical_source_bounds(x, media.facts(), segment=r, timeline_fps=25)
                        self.assertEqual(proof["end_exclusive"], 9+span)
                        self.assertLess(proof["last_projected_frame"], 9+span)
                    x.end += 1
                    with self.assertRaises(RuntimeError):
                        redit.checked_physical_source_bounds(x, media.facts(), segment=r, timeline_fps=25)

    def test_seconds_confirm_first_or_one_early_only(self):
        for seconds in (72 / 24, 74 / 24, -1, float("nan"), float("inf"), None, True):
            with self.subTest(seconds=seconds), self.assertRaises(RuntimeError):
                self.item.seconds = seconds
                self.measured()
        self.item.GetSourceStartTime = None
        with self.assertRaises(RuntimeError):
            self.measured()
        self.item.begin = 73
        self.assertEqual(self.measured()["end_inclusive"], 648)

    def test_anchored_seconds_accept_inclusive_or_exclusive_end_only(self):
        for end in (648,649):
            self.item.end = end
            for time,basis in ((648/24,"seconds"),(649/24,"seconds"),(round(649/24,6),"seconds"),
                               (None,"unavailable")):
                with self.subTest(end=end,time=time):
                    self.item.GetSourceEndTime = lambda:time
                    proof = self.measured()
                    self.assertEqual(proof["source_end_time_raw"],time)
                    self.assertEqual(proof["source_end_time_basis"],basis)
                    self.assertEqual(proof["source_end_seconds"],time if basis=="seconds" else None)
                    self.assertEqual((proof["media_kind"],proof["planned_in"],proof["planned_out"]),
                                     ("video",73,649))
            for time in (1.0, 18.0, 27.125, 29.0, 648.0, 649.0, 999.0):
                self.item.GetSourceEndTime = lambda:time
                with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
                    self.measured()

    def test_seconds_may_not_pass_the_physical_edge_even_by_one_frame(self):
        for first,stop,begin,length in [(25,721,25,725),(73,649,72,600)]:
            for kind in ("audio","video"):
                for end in (stop-1,stop):
                    row=make_row(first,stop,length,kind=kind)
                    media=SourceMedia(row)
                    x=SourceItem(row,media,begin,end)
                    tl=SourceTimeline(x)
                    for time in ((stop-1)/24,stop/24,stop/24+0.5e-6):
                        x.GetSourceEndTime=lambda:time
                        self.assertEqual(clips.validate(x,tl,row,media.facts())["source_end_time_basis"],"seconds")
                    for time in ((stop-2)/24,stop/24+2e-6,(stop+1)/24,(stop+2)/24,float(stop)):
                        x.GetSourceEndTime=lambda:time
                        with self.subTest(first=first,kind=kind,end=end,time=time), self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
                            clips.validate(x,tl,row,media.facts())

    def test_matching_frame_pair_needs_exact_integer_start_and_same_origin(self):
        for kind in ("audio","video"):
            row=make_row(25,721,725,kind=kind)
            media=SourceMedia(row)
            x=SourceItem(row,media,25,721)
            tl=SourceTimeline(x)
            x.GetSourceEndTime=lambda:721/24
            original=clips.validate(x,tl,row,media.facts())
            x.seconds=25.0
            for value in (720.0,721.0):
                x.GetSourceEndTime=lambda:value
                observed=clips.validate(x,tl,row,media.facts())
                self.assertEqual(observed["source_start_time_basis"],"frame_coordinate")
                self.assertEqual(observed["source_end_time_basis"],"frame_coordinate")
                self.assertIsNone(observed["source_start_seconds"])
                self.assertIsNone(observed["source_end_seconds"])
                self.assertEqual((observed["source_start_time_raw"],observed["source_end_time_raw"]),(25.0,value))
                timeline.verify_source_edges(tl,[dict(row=row,proof=original)])
            for value in (None,721/24,719.0,722.0):
                x.GetSourceEndTime=lambda:value
                with self.assertRaises(RuntimeError):
                    clips.validate(x,tl,row,media.facts())
            x.seconds=25/24
            x.GetSourceEndTime=lambda:721/24
            timeline.verify_source_edges(tl,[dict(row=row,proof=observed)])
        self.item.seconds=73.0
        self.item.GetSourceEndTime=lambda:649.0
        with self.assertRaises(RuntimeError):
            self.measured()
        self.item.begin=73
        self.media=self.item.media=SourceMedia(self.row,origin=50)
        self.item.seconds=23.0
        with self.assertRaises(RuntimeError):
            self.measured()
        self.item.GetSourceEndTime=lambda:599.0
        self.assertEqual(self.measured()["source_time_origin_frame"],50)

    def test_downsampled_last_projected_frame_is_a_valid_lower_bound(self):
        row=make_row(7,37,25,30)
        media=SourceMedia(row)
        x=SourceItem(row,media,7,37)
        tl=SourceTimeline(x)
        for frame in (35,36,37):
            x.GetSourceEndTime=lambda:frame/30
            self.assertEqual(clips.validate(x,tl,row,media.facts())["last_projected_frame"],35)
        for frame in (34,38):
            x.GetSourceEndTime=lambda:frame/30
            with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
                clips.validate(x,tl,row,media.facts())

    def test_optional_end_clock_never_creates_an_independent_start(self):
        self.item.GetSourceEndTime = lambda:649/24
        for start in (None,3.0):
            self.item.seconds = start
            with self.assertRaisesRegex(RuntimeError,"source_end_time_raw"):
                self.measured()
        self.item.begin = 73
        self.item.seconds = None
        self.item.GetSourceEndTime = lambda:999.0
        self.assertEqual(self.measured()["source_end_time_basis"],"unit_unverified")
        row = make_row(0,576,600)
        media = SourceMedia(row)
        x = SourceItem(row,media,0,576)
        x.GetSourceEndTime = lambda:12345.0
        self.assertEqual(clips.validate(x,SourceTimeline(x),row,media.facts())["source_end_time_basis"],
                         "unit_unverified")

    def test_legacy_zero_start_still_needs_an_actual_zero_readback(self):
        row=make_row(0,576,600)
        media=SourceMedia(row)
        item=SourceItem(row,media,0,576)
        tl=SourceTimeline(item)
        proof=clips.validate(item,tl,row,media.facts())
        proof["source_start_seconds"]=0.0
        proof.pop("source_start_time_basis")
        proof.pop("source_start_time_raw")
        stored=[dict(row=row,proof=proof)]
        timeline.verify_source_edges(tl,stored)
        item.seconds=None
        with self.assertRaisesRegex(RuntimeError,"源起始时间缺失"):
            timeline.verify_source_edges(tl,stored)

    def test_optional_end_clock_is_not_required_on_ordinary_or_unsupported_tracks(self):
        def unavailable(): raise NotImplementedError("no native getter")
        self.item.GetSourceEndTime = unavailable
        self.assertIn("unavailable",self.measured()["source_end_time_basis"])
        for invalid in (float("nan"),float("inf"),-1,True):
            self.item.GetSourceEndTime = lambda:invalid
            proof = self.measured()
            json.dumps(proof,allow_nan=False)
            self.assertIsNone(proof["source_end_seconds"])
        row = make_row(140,529,405)
        media = SourceMedia(row)
        x = SourceItem(row,media,139,528)
        x.GetSourceStartTime = lambda:self.fail("ordinary cut read source time")
        x.GetSourceEndTime = lambda:self.fail("ordinary cut read end time")
        clips.validate(x,SourceTimeline(x),row,media.facts())

    def test_end_seconds_tolerate_origin_and_reopen_representation_but_not_drift(self):
        self.media = self.item.media = SourceMedia(self.row,origin=50)
        self.item.seconds = (73-50)/24
        self.item.GetSourceEndTime = lambda:(649-50)/24
        proof = self.measured()
        bound = [dict(row=self.row,proof=proof)]
        for time in (598/24,599/24,None):
            self.item.GetSourceEndTime = lambda:time
            timeline.verify_source_edges(self.tl,bound)
        for time in (648/24,649/24,648.0,649.0,598.0,599.0,501.25):
            self.item.GetSourceEndTime = lambda:time
            with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
                timeline.verify_source_edges(self.tl,bound)

    def test_nonzero_native_origin_and_relative_seconds(self):
        self.media = SourceMedia(self.row, origin=50)
        self.item.media = self.media
        for self.item.seconds in (73/24, (73-50)/24):
            self.assertEqual(self.measured()["native_start"], 50)
        self.media = SourceMedia(self.row, origin=73)
        self.item.media = self.media
        with self.assertRaises(RuntimeError):
            self.measured()
        self.media = SourceMedia(self.row, origin=1)
        self.item.media = self.media
        self.item.seconds = 72/24
        with self.assertRaises(RuntimeError):
            self.measured()

    def test_live_rate_and_source_clock_precision(self):
        self.item.seconds = round(73/24,6)
        self.assertEqual(self.measured()["start"], 73)
        self.item.seconds += .00001
        with self.assertRaisesRegex(RuntimeError,"source_start_seconds"):
            self.measured()
        self.item.seconds = 73/24
        self.tl.fps = "24"
        with self.assertRaisesRegex(RuntimeError,"时间线帧率"):
            self.measured()

    def test_portable_resume_uses_matching_source_validator(self):
        import native_export
        old = Path(__file__).parent / "previous" / "engine/resolve_components/scripts"
        job = {"plugin_scripts": str(old)}
        # A portable overlay can run this suite from a separate test tree.
        # Match the active native engine and its actual Resolve validator.
        expected = Path(clips.__file__).resolve().parents[1] / "resolve_components/scripts"
        self.assertEqual(Path(redit.__file__).resolve().parent, expected)
        self.assertEqual(native_export._executor_scripts(job), expected)
        self.assertEqual(job["plugin_scripts"], str(old))
        external = Path(__file__).parent / "custom"
        self.assertEqual(native_export._executor_scripts(dict(plugin_scripts=str(external))), external.resolve())

    def test_no_general_plus_one_tolerance(self):
        facts = self.media.facts()
        with self.assertRaises(RuntimeError):
            redit.checked_physical_source_bounds(self.item, facts)
        with self.assertRaises(RuntimeError):
            redit.checked_measured_range(self.item, self.row, dict(facts,native_range_duration={"duration":600}))
        for attr, value in [("begin", 71), ("begin", 74), ("begin", -1), ("begin", 72.5),
                            ("end", 650), ("end", 649.01), ("end", float("nan")),
                            ("length", 599), ("length", 601), ("offset", 1758), ("enabled", False),
                            ("speed", {"Percentage": 99}), ("speed", {"Percentage": 100, "Reverse": True}),
                            ("speed", {"Percentage": 100, "FreezeFrame": True})]:
            with self.subTest(attr=attr, value=value), self.assertRaises(RuntimeError):
                self.item = SourceItem(self.row, self.media, 72, 649)
                setattr(self.item, attr, value)
                self.measured()
        self.item = SourceItem(self.row, self.media, 72, 649)
        for extra in (dict(fps=25), dict(fps=23.976), dict(fps=None), dict(media_kind="still"),
                      dict(conflicting_bounds=True), dict(native_range_duration={"duration":600})):
            with self.subTest(extra=extra), self.assertRaises(RuntimeError):
                clips.validate(self.item, self.tl, self.row, dict(facts, **extra))

    def test_same_rate_fractional_or_outside_plan_stays_rejected(self):
        for row, high in [(make_row(fps=25, duration=576), 649), (make_row(74, 649, 598), 649),
                          (make_row(73, 648, 598), 649), (make_row(73, 650, 601), 649),
                          (make_row(duration=601), 649)]:
            media = SourceMedia(row, high=high)
            x = SourceItem(row, media, row["in"], high)
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                clips.validate(x, self.tl, row, media.facts())
        self.item.end = 648
        with self.assertRaises(RuntimeError):
            clips.validate(self.item, self.tl, dict(self.row, out=650), self.media.facts())

    def test_existing_audio_and_inclusive_video_readbacks(self):
        self.item.end = 648
        self.assertEqual(self.measured()["endpoint_convention"], "inclusive_video")
        self.item.end = 649
        facts = dict(self.media.facts(), media_kind="audio")
        result = redit.checked_physical_source_bounds(self.item, facts)
        self.assertEqual((result["start"],result["end_inclusive"],result["endpoint_convention"]),
                         (72,648,"half_open_audio"))
        self.item.end += 1
        with self.assertRaises(RuntimeError):
            redit.checked_physical_source_bounds(self.item, facts)

    def test_plugin_card_coverage_does_not_claim_nonexistent_frame(self):
        plan = dict(fps=25, video=[self.row])
        for high in (649, 700):
            self.item.media = SourceMedia(self.row, high=high)
            row, = redit.native_video_rows(self.tl, plan)
            self.assertEqual((row["in"],row["out"]), (73,649))
        self.item.media = self.media
        self.item.end = 650
        self.assertIn("read_error", redit.native_video_rows(self.tl, plan)[0])

    def test_plugin_synchronous_audio_receipt_reopens_with_raw_anchors(self):
        from types import SimpleNamespace
        r = dict(make_row(kind="audio", path=str(Path(__file__).resolve())), role="original", gain_db=0)
        media = SourceMedia(r)
        x = SourceItem(r, media, 72, 649)
        tl = SourceTimeline(x)
        media.GetUniqueId = lambda: "media"
        x.GetUniqueId = lambda: "item"
        tl.GetUniqueId = lambda: "timeline"
        x.GetProperties = lambda: {"AudioVolumeEnabled": True, "AudioVolume": 0}
        tl.GetNormalizeAudioModes = lambda: ["Sample Peak Program", "True Peak"]
        tl.NormalizeAudioLevel = lambda items, options: items == [x]
        sdk = SimpleNamespace(NORMALIZE_AUDIO_SET_LEVEL_RELATIVE=1, NORMALIZE_AUDIO_SET_LEVEL_INDEPENDENT=2)
        project = SimpleNamespace(GetUniqueId=lambda: "project")
        policy = dict(schema_version=1,roles={
            "original":dict(normalization_mode="Sample Peak Program",set_level_mode="relative",target_level=-3),
            "music":dict(normalization_mode="True Peak",set_level_mode="independent",target_level=-10)})
        plan = dict(audio=[r],fps=25,audio_normalization=policy)
        receipt = audio_normalization.apply_native_normalization(sdk,project,tl,plan)
        self.assertEqual(receipt["status"], "applied", receipt)
        saved, = receipt["items"]
        self.assertEqual((saved["source_start"],saved["source_end"]), (72,649))
        self.assertEqual(saved["source_endpoint_convention"], "half_open_mixed_video")
        def status():
            return audio_normalization.verify_native_normalization(project,tl,plan,receipt)["status"]
        self.assertEqual(status(), "verified")
        self.assertTrue(redit.verify_pending_normalization_content(tl,plan,receipt)["native_content_verified"])
        x.seconds = 72/24
        self.assertEqual(status(), "invalid")
        x.seconds = 73/24
        x.end = 650
        self.assertEqual(status(), "invalid")
        x.end = 648
        self.assertEqual(status(), "invalid")  # valid alone, raw saved receipt still changed

    def test_plugin_exact_measurement_cannot_use_boundary_compatibility(self):
        r = make_row(kind="audio")
        media = SourceMedia(r)
        x = SourceItem(r, media, 72, 649)
        fact = dict(r,record_at=r["at"],timeline_fps=25)
        plan = dict(audio=[r],fps=25,native_range_duration_evidence=[fact])
        with self.assertRaisesRegex(ValueError,"physical source"):
            audio_normalization.native_items(SourceTimeline(x),plan)

    def test_resume_and_import_reprove_clock_not_only_raw_snapshot(self):
        proof = self.measured()
        stored = json.loads(json.dumps([dict(row=self.row, proof=proof)]))
        timeline.verify_source_edges(self.tl, stored)
        for attr, value in [("seconds", 72/24), ("begin", 73), ("end", 648),
                            ("speed", {"Percentage": 50}), ("media", SourceMedia(self.row, high=650)),
                            ("media", SourceMedia(dict(self.row,path="other.mp4")))]:
            x = SourceItem(self.row, self.media, 72, 649)
            setattr(x, attr, value)
            with self.subTest(attr=attr), self.assertRaises(RuntimeError):
                timeline.verify_source_edges(SourceTimeline(x), stored)
        self.tl.fps = "24"
        with self.assertRaises(RuntimeError):
            timeline.verify_source_edges(self.tl, stored)
        with self.assertRaises(RuntimeError):
            timeline.verify_source_edges(SourceTimeline(), stored)
        timeline.verify_source_edges(None, [])


if __name__ == "__main__":
    unittest.main()
