"""Resolve 21.1 interchange evidence and failure guards. No live SDK or media."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
import math
import shutil
import sys
import tempfile
import unittest
from xml.sax.saxutils import escape

ENGINE = Path(__file__).resolve().parents[1]/'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE/'resolve_components/scripts')]
from native import clips, volume_draft, volume_keys as keys
from music_envelope import gain_db_at

# EffectFiltersBA of a native 21.1 clip with two linear audio keys, no media.
GOLD = ('000000020000005e8128b52ffd2063a5020054040a61087c38004a35085f1a0b0a0911'
        '34b1133bb11317c05224ffffffe06001000000000c009e0000008062271ac04a0f0861'
        '0000000000c050404a0f08628042404a004a000400343769d572a6bbcd773e01')
CLOCK = 90000
APP = SimpleNamespace(GetVersion=lambda:[21,1,0,14,''], EXPORT_DRT=99)


def row(a=-0.5, b=-4.5, *, first=150, ramp=(64,80), length=805):
    points = [dict(frame=f, gain_db=v) for f,v in
              [(0,a), (ramp[0],a), (ramp[1],b), (length,b)]]
    return dict(kind='audio', track=3, at=176, duration=length, role='配乐',
                **{'in':first, 'out':first+length}, path='D:\\样例\\温情 & 对白.mp3',
                source_fps=25, gain_db=a, native_fades=dict(fade_in=8, fade_out=19),
                gain_envelope=dict(version=1, interpolation='linear_amplitude', points=points))


def static(target):
    fades = target['native_fades']
    return keys._pack(b'\x08\x7c\x38\x00', [keys._scalar(95, target['gain_db']),
                      keys._scalar(97, fades['fade_in']), keys._scalar(98, fades['fade_out']), b'', b''])


def drt(path, item, *, damaged=False, duplicate=False, filter_value=None):
    def clip(track, effect):
        xml = f'<Sm2TiAudioClip DbId="{track}"><MediaFilePath>{escape(item["path"])}</MediaFilePath>'
        xml += f'<MediaRef>asset</MediaRef><Start>{CLOCK+item["at"]}</Start>'
        xml += f'<Duration>{item["duration"]}</Duration><In>{item["in"]}</In>'
        xml += (f'<EffectFiltersBA>{effect}</EffectFiltersBA>' if effect else '<EffectFiltersBA/>')
        return '<Element>'+xml+'</Sm2TiAudioClip></Element>'
    def track(i):
        body = clip(i, GOLD) if i==1 else ''
        if i == 3:
            body = clip(i, static(item) if filter_value is None else filter_value)
            if duplicate:
                body += body
        return '<Element><Sm2TiTrack><Items>'+body+'</Items></Sm2TiTrack></Element>'
    xml = '<Root><VideoTrackVec/><AudioTrackVec>'+''.join(track(i) for i in range(1,7))
    xml += '</AudioTrackVec><SubtitleTrackVec/></Root>'
    if damaged:
        xml = xml.replace('<In>150</In>', '<In>151</In>')
    with ZipFile(path, 'x') as z:
        z.writestr('project.xml', b'project')
        z.writestr('MediaPool/Master/成片/MpFolder.xml', b'assets')
        z.writestr('SeqContainer/episode.xml', xml.encode('utf8'))


class Timeline:
    def __init__(self, ident, name, path):
        self.ident, self.name, self.path = ident, name, path
        self.custom = '1'
    def GetUniqueId(self): return self.ident
    def GetName(self): return self.name
    def SetName(self, name):
        self.name=name
        return True
    def GetStartFrame(self): return CLOCK
    def GetSetting(self, field): return self.custom
    def SetSetting(self, field, setting):
        self.custom=setting
        return True
    def Export(self, dest, export_type):
        if export_type!=99:
            raise AssertionError('unexpected export type')
        shutil.copyfile(self.path,dest)
        return True


class Project:
    def __init__(self, first):
        self.current = first
        self.timelines=[first]
        self.fail=''
    def GetTimelineCount(self): return len(self.timelines)
    def GetTimelineByIndex(self, index): return self.timelines[index-1]
    def GetCurrentTimeline(self): return self.current
    def SetCurrentTimeline(self, timeline):
        self.current=timeline
        return True
    def GetMediaPool(self): return self
    def ImportTimelineFromFile(self, path):
        if self.fail=='foreign':
            return self.current
        new=Timeline('candidate','import',self.current.path if self.fail=='drop' else path)
        self.timelines.append(new)
        self.current=new
        if self.fail=='extra':
            self.timelines.append(Timeline('unknown','viewer',path))
        return new


class VolumeKeys(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir=Path(tmp.name)
        self.a,self.b=self.dir/'source.drt',self.dir/'result.drt'
        self.target=row()
        self.original=Timeline('original','53',self.a)
        self.project=Project(self.original)

    def test_native_curve_two_keys_known_payload(self):
        decoded=keys.decode_filter(GOLD)
        self.assertEqual(decoded['points'], [(352,-5.769230769230763),(414,-6.538461685180664)])
        self.assertEqual(decoded['native_fades'],dict(fade_in=67,fade_out=37))
        r=row(decoded['gain_db'],decoded['points'][1][1],first=0,ramp=(352,414),length=817)
        r['native_fades']=decoded['native_fades']
        result=keys.encode_filter(static(r),r)
        # Zstandard versions may choose different encodings. All fields, tags
        # and doubles must match independently exported Resolve bytes.
        self.assertEqual(keys._unpack(result), keys._unpack(GOLD))

    def test_source_clock_and_loudness_accuracy_both_directions(self):
        for a,b in [(-.5,-4.5),(-4.5,1),(1,-3),(0,-.9),(-1,0),(-10,-18)]:
            r=row(a,b,ramp=(50,82))
            points=keys.key_points(r)
            self.assertEqual((points[0],points[-1]),((200,a),(232,b)))
            for (x,u),(y,v) in zip(points,points[1:]):
                for k in range(41):
                    d=k/40
                    expected=gain_db_at(dict(r,record_length_frames=805),x+(y-x)*d-150)
                    self.assertLess(abs((1-d)*u+d*v-expected),.023)
                    self.assertAlmostEqual(20*math.log10((1-d)*10**(u/20)+d*10**(v/20)),expected,places=9)
            self.assertEqual(keys.decode_filter(keys.encode_filter(static(r),r))['points'],points)

    def test_zero_start_and_no_existing_effect_field(self):
        r=row(0,-1)
        r.update(native_fades={'fade_in':0,'fade_out':0})
        drt(self.a,r,filter_value='')
        result=keys.encode_filter('',r)
        self.assertTrue(keys._unpack(result)[1][0].startswith(b'\x08\x5f\x52'))
        self.assertEqual(keys.rewrite_drt(self.a,self.b,[r],CLOCK),dict(clips=1,keyframes=2))

    def test_drt_exact_changes_and_persisted_evidence(self):
        r=self.target
        drt(self.a,r)
        before=self.a.read_bytes()
        receipt=keys.rewrite_drt(self.a,self.b,[r],CLOCK)
        self.assertEqual(receipt,dict(clips=1,keyframes=len(keys.key_points(r))))
        self.assertEqual(self.a.read_bytes(),before)
        with ZipFile(self.a,metadata_encoding='utf8') as left,ZipFile(self.b,metadata_encoding='utf8') as right:
            self.assertEqual(left.namelist(),right.namelist())
            for name in left.namelist():
                expected=left.read(name).replace(static(r).encode(),keys.encode_filter(static(r),r).encode())
                self.assertEqual(expected,right.read(name))
        t=Timeline('proof','53',self.b)
        with keys.export_session(APP):
            keys.verify_timeline(t,[clips.audio_window(r)])
        with self.assertRaises(FileExistsError):
            keys.rewrite_drt(self.a,self.b,[r],CLOCK)

    def test_readback_rejects_missing_changed_or_retimed_keys(self):
        r=self.target
        drt(self.a,r)
        keys.rewrite_drt(self.a,self.b,[r],CLOCK)
        for changed in (dict(r,track=4),dict(r,at=175),dict(r,path='wrong'),dict(r,duration=800),
                        dict(r,source_fps=24),dict(r,role='同期声'),row(b=-4.4),row(ramp=(63,80))):
            with self.subTest(changed=changed),self.assertRaises((ValueError,RuntimeError)):
                keys._inspect_drt(self.b,keys._targets([changed]),CLOCK)
        with self.assertRaises(RuntimeError):
            keys._inspect_drt(self.a,keys._targets([r]),CLOCK)
        with self.assertRaises(RuntimeError):
            keys._targets([r,r])

    def test_refuse_preexisting_curve_unknown_filter_shape_or_fraction(self):
        r=self.target
        hdr, slots=keys._unpack(static(r))
        altered=keys._pack(hdr,[*slots[:3],b'\x08\x63',b''])
        for f in (GOLD,keys.encode_filter(static(r),r),static(r)[:-2],altered,'xx','000000020000000180'):
            with self.subTest(f=f),self.assertRaises(RuntimeError):
                keys.encode_filter(f,r)
        self.assertRaises(RuntimeError,keys.key_points,row(ramp=(72,73)))

    def test_duplicate_or_wrong_trim_stops_before_output(self):
        for i,arg in enumerate([{'damaged':True},{'duplicate':True}]):
            path=self.dir/f'source{i}.drt'
            drt(path,self.target,**arg)
            with self.assertRaises(RuntimeError):
                keys.rewrite_drt(path,self.b,[self.target],CLOCK)
            self.assertFalse(self.b.exists())

    def swap(self,validate=lambda _:None):
        return keys.replace_draft(APP,self.project,self.original,[self.target],
                                  self.dir,lambda:None,validate)

    def test_sandbox_import_preserves_draft_and_inheritance(self):
        drt(self.a,self.target)
        self.original.custom='0'
        candidate,report=self.swap(lambda t:self.assertIs(self.project.current,t))
        self.assertEqual(candidate.GetSetting('useCustomSettings'),'0')
        self.assertEqual(report['clips'],1)
        self.assertEqual(self.original.name,'53')
        self.assertEqual(len(self.project.timelines),2)

    def test_no_silent_acceptance_of_flattened_curve(self):
        drt(self.a,self.target)
        self.project.fail='drop'
        with self.assertRaisesRegex(RuntimeError,'关键帧'):
            self.swap()
        self.assertIs(self.project.current,self.original)
        self.assertEqual(self.original.name,'53')

    def test_untrusted_imported_identity_is_never_renamed(self):
        drt(self.a,self.target)
        for fail in ('foreign','extra'):
            self.project=Project(self.original)
            self.project.fail=fail
            with self.assertRaisesRegex(RuntimeError,'唯一'):
                self.swap()
            self.assertEqual(self.original.name,'53')

    def test_failed_verification_does_not_take_over_user_selection(self):
        drt(self.a,self.target)
        other=Timeline('other','other',None)
        def change(t):
            self.project.SetCurrentTimeline(other)
        with self.assertRaisesRegex(RuntimeError,'切换'):
            self.swap(change)
        self.assertIs(self.project.current,other)

    def test_new_project_save_failure_preserves_committed_music_timeline(self):
        if __package__:
            from .test_native_maintenance import ProjectWriteTests, fixture
        else:
            from test_native_maintenance import ProjectWriteTests, fixture
        case = ProjectWriteTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        project = case.project
        project.timelines.clear()
        project.active = None
        journal = case.offline.work/'resolve/新工程制作记录.json'
        draft = Timeline('draft', '15', self.a)
        candidate = Timeline('candidate', '15', self.b)

        def build(app, manager, current, job, attempt, *args):
            register = job['_native_register']
            current.timelines.append(draft)
            current.SetCurrentTimeline(draft)
            register('timeline', draft)
            current.timelines.append(candidate)
            register('music_candidate', candidate)
            current.SetCurrentTimeline(candidate)
            current.timelines.remove(draft)
            register('music_commit', candidate)
            register('music_save', candidate)
            # The write-ahead record must be durable before the SDK can fail.
            record = fixture.read(journal)['episodes']['15']
            self.assertTrue(record['music_save_started'])
            self.assertEqual(record['music_binding'], dict(draft='draft', candidate='candidate'))
            self.assertNotIn('music_pending', record)
            self.assertTrue(manager.SaveProject())
            raise RuntimeError('模拟保存后重新导出 DRT 失败')

        with patch.object(project, 'DeleteTimelines', wraps=project.DeleteTimelines) as delete:
            with self.assertRaisesRegex(RuntimeError, '已进入保存阶段.*模拟保存后重新导出 DRT 失败'):
                case.retry_new_project(build)
            with self.assertRaisesRegex(RuntimeError, '上次制作中断'):
                case.retry_new_project(build)
            delete.assert_not_called()
        self.assertEqual(project.timelines, [candidate])
        self.assertEqual(len(case.offline.saves), 1)

    def test_append_retry_refuses_cleanup_after_only_interior_gain_changes(self):
        if __package__:
            from . import test_append_source_edges as fixture
        else:
            import test_append_source_edges as fixture
        r = self.target
        initial = keys.encode_filter(static(r), r)
        points = keys.decode_filter(initial)['points']
        self.assertGreaterEqual(len(points), 3)
        middle = len(points)//2
        frame, db = points[middle]
        header, slots = keys._unpack(initial)
        old = keys._LINEAR.pack(frame, 0, 12, db)
        self.assertEqual(slots[0].count(old), 1)
        slots[0] = slots[0].replace(old, keys._LINEAR.pack(frame, 0, 12, db + .25))
        edited = keys._pack(header, slots)
        points[middle] = (frame, db + .25)
        self.assertEqual(keys.decode_filter(edited)['points'], points)
        drt(self.a, r, filter_value=initial)
        drt(self.b, r, filter_value=edited)

        candidate = fixture.Edit('15')
        candidate.GetTrackCount = lambda kind: 6 if kind == 'audio' else 1
        item = fixture.SourceItem(r, fixture.SourceMedia(r), r['in'], r['out'])
        item.GetName = lambda: '配乐'
        item.GetProperties = lambda: dict(AudioVolume=r['gain_db'])
        candidate.items.append(item)
        export = Timeline(candidate.GetUniqueId(), '15', self.a)
        candidate.Export = export.Export
        project = Project(candidate)
        record = dict(phase='failed', timeline_uid=candidate.GetUniqueId(),
                      music_binding=dict(draft='draft', candidate=candidate.GetUniqueId()))
        append = fixture.append_project
        with keys.export_session(APP):
            before = append.owned_fingerprint(project, record)
            record['failure_fingerprint'] = before
            append.verify_retry_cleanup(project, record)
            export.path = self.b
            after = append.owned_fingerprint(project, record)
            self.assertEqual(before['timeline']['state'], after['timeline']['state'])
            self.assertNotEqual(before['timeline']['audio_fingerprint'], after['timeline']['audio_fingerprint'])
            with self.assertRaisesRegex(RuntimeError, '已被人工修改'):
                append.verify_retry_cleanup(project, record)

    def test_interleaved_effect_indices_and_old_job_preservation(self):
        from test_music_envelope_rc18 import pair
        a,b=pair()
        original={'audio':[a,dict(role='sfx',track=5),b,dict(role='sfx',track=6)]}
        args=APP,self.project,original,{clips.file_key(a['path']):dict(fps=25)},{3:{'x':4}},{1}
        self.assertIs(volume_draft.plan_for_write(*args)[0],original)
        original['music_volume_keys']=1
        prior=deepcopy(original)
        plan,selected,skipped,note=volume_draft.plan_for_write(*args)
        self.assertEqual(original,prior)
        self.assertEqual((len(plan['audio']),selected,skipped,note),(3,{2:{'x':4}},{1},None))
        self.assertIn('gain_envelope',plan['audio'][0])
        old=SimpleNamespace(GetVersion=lambda:[20,3,2,0,''])
        fallback=volume_draft.plan_for_write(old,*args[1:])
        self.assertIs(fallback[0],original)
        self.assertIn('交叉淡化',fallback[3])
        with self.assertRaises(RuntimeError):
            volume_draft.plan_for_write(*args[:4],{2:{}},set())


if __name__=='__main__':
    unittest.main()
