"""Offline current-project append journal, including late save and restart failures."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

if __package__:
    from .test_native_source_edges import SourceItem, SourceMedia, SourcePool, SourceTimeline, clips, make_row, timeline
else:
    from test_native_source_edges import SourceItem, SourceMedia, SourcePool, SourceTimeline, clips, make_row, timeline
import append_project
import export_recovery
import native_export
import run_job
from native import templates
from native.state import read, write


class Edit(SourceTimeline):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.position="01:00:01:00"
    def GetUniqueId(self): return "id-"+self.name
    def GetName(self): return self.name
    def GetCurrentTimecode(self): return self.position
    def SetCurrentTimecode(self,value):
        self.position=value
        return True
    def GetEndFrame(self): return self.GetStartFrame()+600
    def GetTrackName(self,kind,index): return kind+str(index)
    def GetIsTrackLocked(self,kind,index): return False


class Project:
    """The media pool is also an empty root folder in this offline double."""
    def __init__(self):
        self.original=Edit("已有时间线")
        self.timelines=[self.original]
        self.active=self.original
    def GetName(self): return "离线工程"
    def GetUniqueId(self): return "offline-id"
    def GetCurrentTimeline(self): return self.active
    def GetTimelineCount(self): return len(self.timelines)
    def GetTimelineByIndex(self,i): return self.timelines[i-1]
    def SetCurrentTimeline(self,item):
        self.active=item
        return True
    def GetSetting(self,key=None):
        settings={"timelineFrameRate":"30"}
        return settings if key is None else settings[key]
    def IsRenderingInProgress(self): return False
    def GetMediaPool(self): return self
    def GetCurrentFolder(self): return self
    def GetRootFolder(self): return self
    def GetClipList(self): return []
    def GetSubFolderList(self): return []
    def SetCurrentFolder(self,folder): return folder is self
    def DeleteTimelines(self,*args): raise AssertionError("must never withdraw a possible commit")


class AppendSourceEdges(unittest.TestCase):
    def setUp(self):
        contexts=ExitStack()
        self.addCleanup(contexts.close)
        self.root=Path(contexts.enter_context(TemporaryDirectory())).resolve()
        self.work=self.root/"work"
        self.journal=self.work/"resolve/当前工程追加记录.json"
        self.project=Project()
        self.exports=[]
        self.saves=[]
        self.builds=[]
        self.end_value=649/24
        self.hook=None
        self.raw_end=649
        self.ordinary=False
        self.app=SimpleNamespace(GetCurrentPage=lambda:"edit",GetProjectManager=lambda:self)
        self.job=dict(id="offline",output_dir=str(self.root/"artifacts"),project_mode="current",
                      target_project_uid=self.project.GetUniqueId(),target_project_name=self.project.GetName(),
                      _selected_templates=dict(local=True))
        for target,name,replacement in (
            (native_export,"resolve_lock",nullcontext),
            (native_export,"sdk",lambda *_:nullcontext(self.app)),
            (templates,"prepare_fonts",lambda *_:{}),
            (templates,"confirm_bound",lambda *_:None),
            (export_recovery,"guard",lambda *_:None),
            (timeline,"build",self.build),
        ):
            contexts.enter_context(patch.object(target,name,replacement))

    def GetCurrentProject(self): return self.project

    def SaveProject(self):
        record=read(self.journal)["episodes"].get("15") if self.journal.is_file() else None
        self.saves.append(record)
        if self.hook:
            self.hook(record)
        return True

    def ExportProject(self,name,path,include_stills):
        target=Path(path)
        self.assertEqual(target.parent,self.root/"artifacts")
        target.write_bytes(b"simulated project, no Resolve")
        self.exports.append(target)
        return True

    def build(self,app,manager,project,job,attempt,plan,selected,scale):
        n=job["episode"]
        self.builds.append(n)
        tl=Edit(n)
        project.timelines.append(tl)
        project.SetCurrentTimeline(tl)
        job["_native_register"]("timeline",tl)
        for kind in ("video","audio"):
            r=make_row(kind=kind,at=0)
            media=SourceMedia(r,high=700 if self.ordinary else 649)
            item=SourceItem(r,media,72,self.raw_end)
            item.GetName=lambda:"source"
            def seconds():
                self.assertIs(project.active,tl)
                return 73/24
            item.GetSourceStartTime=seconds
            item.GetSourceEndTime=lambda:self.end_value
            clips.append(tl,SourcePool(tl,item),media,r,media.facts(),source_edges=job["_source_edges"])
        if job["_source_edges"]:
            timeline.verify_source_edges(tl,job["_source_edges"])
            write(attempt/"源片边界核对.json",job["_source_edges"])
        return project,tl,dict(duration=600)

    def run_append(self,*numbers):
        prepared=[dict(job=dict(episode=n),work=self.work/n,plan=dict(fps=25,episode=n))
                  for n in numbers or ("15",)]
        try:
            return append_project.append(self.job,self.work,prepared,lambda *_:None,False)
        finally:
            self.assertIs(self.project.active,self.project.original)

    def record(self):
        return read(self.journal)["episodes"]["15"]

    def test_write_ahead_save_resume_and_multi_episode_backup(self):
        first=self.run_append("15","16")
        self.assertEqual(len(first["episodes"]),2)
        self.assertEqual(self.builds,["15","16"])
        pending=next(row for row in self.saves if row and row["phase"]=="save_pending")
        self.assertEqual(len(pending["source_edges"]),2)
        self.assertEqual(pending["source_edges"],self.record()["source_edges"])
        published=self.work/"15/resolve/源片边界核对.json"
        self.assertEqual(read(published),pending["source_edges"])
        published.unlink()
        self.end_value=648/24  # inclusive end, still in the anchored seconds clock
        second=self.run_append("15","16")
        self.assertTrue(all(r["resumed"] for r in second["episodes"]))
        self.assertEqual(self.builds,["15","16"])
        self.assertEqual(read(published),pending["source_edges"])
        self.assertEqual(len(self.project.timelines),3)

    def test_after_save_drift_is_retained_and_blocks_recovery_until_corrected(self):
        self.raw_end=648
        def modify(record):
            if record and record["phase"]=="save_pending":
                self.end_value=15.25
        self.hook=modify
        with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
            self.run_append()
        self.assertEqual(self.record()["phase"],"completed_receipt_pending")
        self.assertEqual(len(self.record()["source_edges"]),2)
        self.assertEqual(len(self.project.timelines),2)
        self.assertFalse((self.work/"15/resolve/当前工程追加核验.json").exists())
        self.hook=None
        saved=len(self.saves)
        with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
            self.run_append()
        self.assertEqual(len(self.saves),saved)
        self.end_value=648/24
        self.assertTrue(self.run_append()["episodes"][0]["resumed"])
        self.assertEqual(self.record()["phase"],"completed")
        self.assertTrue(self.record()["recovered_receipt"])
        self.assertEqual(self.builds,["15"])

    def test_save_pending_revalidates_again_after_recovery_save(self):
        self.run_append()
        journal=read(self.journal)
        journal["episodes"]["15"]["phase"]="save_pending"
        write(self.journal,journal)
        def modify(record):
            if record and record["phase"]=="save_pending":
                self.project.timelines[1].items[1].seconds=3
                self.project.timelines[1].items[1].GetSourceStartTime=lambda:3.0
        self.hook=modify
        with self.assertRaisesRegex(RuntimeError,"source_start_seconds"):
            self.run_append()
        self.assertEqual(self.record()["phase"],"save_pending")
        self.assertEqual(self.builds,["15"])

    def test_completed_receipt_and_pre_journal_sidecar_both_recheck_seconds(self):
        self.run_append()
        self.end_value=100.0
        saves=len(self.saves)
        with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
            self.run_append()
        journal=read(self.journal)
        journal["episodes"]["15"].pop("source_edges")
        write(self.journal,journal)
        with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
            self.run_append()
        self.assertEqual(len(self.saves),saves)
        self.assertEqual(self.builds,["15"])
        self.end_value=None
        self.run_append()
        self.assertEqual(len(self.record()["source_edges"]),2)

    def test_final_backup_rechecks_the_save_before_export(self):
        def modify(record):
            if record and record["phase"]=="completed":
                self.end_value=17.0
        self.hook=modify
        with self.assertRaisesRegex(RuntimeError,"seconds_conflict"):
            self.run_append()
        self.assertEqual(len(self.exports),1)  # backup before the edit only
        self.assertNotIn("last_export",read(self.journal))
        self.assertEqual(self.record()["phase"],"completed")
        self.assertEqual(len(self.project.timelines),2)

    def test_legacy_job_without_edge_receipts_uses_original_resume_checks(self):
        self.ordinary=True
        self.raw_end=648
        self.end_value=None
        self.run_append()
        self.assertNotIn("source_edges",self.record())
        self.assertTrue(self.run_append()["episodes"][0]["resumed"])
        self.assertEqual(self.builds,["15"])

    def test_partial_journal_must_recover_and_verify_missing_tracks(self):
        self.run_append()
        edges=self.record()["source_edges"]
        for kept,missing in (([],1),(edges[:1],1),(edges[1:],0)):
            journal=read(self.journal)
            journal["episodes"]["15"]["source_edges"]=kept
            write(self.journal,journal)
            item=self.project.timelines[1].items[missing]
            getter=item.GetSourceStartTime
            saves,exports=len(self.saves),len(self.exports)
            item.GetSourceStartTime=lambda:3.0
            with self.assertRaisesRegex(append_project.SourceEdgeMismatch,"source_start_seconds"):
                self.run_append()
            self.assertEqual((len(self.saves),len(self.exports)),(saves,exports))
            item.GetSourceStartTime=getter
            self.assertTrue(self.run_append()["episodes"][0]["resumed"])
            self.assertEqual(self.record()["source_edges"],edges)
        self.assertEqual(self.builds,["15"])

    def test_conflicting_journal_and_attempt_are_never_overwritten(self):
        self.run_append()
        journal=read(self.journal)
        journal["episodes"]["15"]["source_edges"][0]["proof"]["raw_end"]=648
        write(self.journal,journal)
        with self.assertRaisesRegex(append_project.SourceEdgeMismatch,"记录冲突"):
            self.run_append()
        self.assertEqual(read(self.journal),journal)
        self.assertEqual(self.builds,["15"])

    def _retry_with_bound_episode(self,change=None):
        calls=[]
        episodes=("14","15","16") if change=="frame" else ("15","16")
        def build(*args):
            number=args[3]["episode"]
            calls.append(number)
            if number=="16" and calls.count("16")==1:
                raise RuntimeError("无法导入媒体 16 simulated")
            return self.build(*args)
        exports=[]
        def progress(number,message):
            if "自动重试" not in message:
                return
            exports.append(len(self.exports))
            self.assertEqual(self.record()["phase"],"completed")
            item=next(t for t in self.project.timelines if t.GetName()=="15").items[1]
            if change=="start":
                item.GetSourceStartTime=lambda:3.0
            if change=="end":
                item.GetSourceEndTime=lambda:10.0
            if change=="frame":
                item.end=648
        entries=[dict(job=dict(episode=n),work=self.work/n,plan=dict(fps=25,episode=n))
                 for n in episodes]
        with patch.object(timeline,"build",build):
            result=run_job.export_prepared(self.job,self.work,entries,progress)
        self.assertEqual(len(exports),1)
        self.assertIs(self.project.active,self.project.original)
        if change is None:
            self.assertEqual(calls,["15","16","16"])
            self.assertTrue(all(ep.get("binding") for ep in result["episodes"]))
            self.assertEqual(self.builds,["15","16"])
            self.assertTrue(result["episodes"][0]["resumed"])
        else:
            self.assertEqual(calls,list(episodes))
            self.assertEqual(len(self.exports),exports[0])
            rows={ep["episode"]:ep for ep in result["episodes"]}
            self.assertTrue(all("error" in rows[n] and not rows[n].get("binding") for n in ("15","16")))
            if "14" in episodes:
                self.assertTrue(rows["14"]["binding"])
                self.assertNotIn("error",rows["14"])
                self.assertEqual(next(t for t in self.project.timelines if t.GetName()=="15").items[1].end,648)
            self.assertEqual(self.record()["phase"],"completed")
            self.assertEqual(self.builds,list(episodes[:-1]))
            self.assertEqual(len(self.project.timelines),len(episodes))

    def test_auto_retry_reuses_completed_episode(self):
        self._retry_with_bound_episode()

    def test_auto_retry_refuses_early_dialogue_start_before_saving(self):
        self._retry_with_bound_episode("start")

    def test_auto_retry_refuses_conflicting_dialogue_end_before_saving(self):
        self._retry_with_bound_episode("end")

    def test_auto_retry_snapshot_drift_invalidates_only_the_changed_binding(self):
        self._retry_with_bound_episode("frame")


if __name__=="__main__":
    unittest.main()
