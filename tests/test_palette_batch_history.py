"""Focused batch reuse identity and provenance regression tests."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
from sfx_batch_history import history_index, match_history


A='a'*64
B='b'*64
C='c'*64
R='d'*64
PATH_A=r'C:\audio\one\hit.wav'
PATH_B=r'C:\audio\two\hit.wav'


def event(path=PATH_A, digest=A, canonical=None, status='added', recording=None):
    proof={'path':path}
    if digest is not None:
        proof['sha256']=digest
    if canonical is not None:
        proof['canonical_sha256']=canonical
    row={'status':status,'library_source':path,'library_provenance':proof}
    if recording is not None:
        row['recording_id']=recording
    return row


class BatchHistoryTests(unittest.TestCase):
    def test_same_path_different_hash_is_not_a_match(self):
        index=history_index([event()])
        self.assertEqual(match_history(index,path=PATH_A,sha256=B),
                         {'count':0,'last_index':None,'match':None})

    def test_distinct_paths_identical_verified_hash_match(self):
        result=match_history(history_index([event()]),path=PATH_B,sha256=A.upper())
        self.assertEqual(result,{'count':1,'last_index':0,'match':'content_hash'})

    def test_verified_canonical_alias_cross_matches_both_hash_namespaces(self):
        previous=history_index([event(digest=A,canonical=C)])
        self.assertEqual(match_history(previous,path=PATH_B,sha256=B,canonical_sha256=C)['count'],0)
        self.assertEqual(match_history(previous,path=PATH_B,sha256=B,canonical_sha256=C,
                                       canonical_verified=True)['match'],'content_hash')
        self.assertEqual(match_history(previous,path=PATH_B,sha256=C)['match'],'content_hash')
        previous2=history_index([event(digest=C)])
        self.assertEqual(match_history(previous2,path=PATH_B,sha256=B,canonical_sha256=C,
                                       canonical_verified=True)['count'],1)

    def test_same_filename_in_different_directories_never_matches(self):
        index=history_index([event(digest=None)])
        self.assertEqual(match_history(index,path=PATH_B,sha256=B)['count'],0)

    def test_path_fallback_only_without_any_valid_prior_hash(self):
        index=history_index([event(digest=None),event(digest=A)])
        result=match_history(index,path=r'c:/audio/one/../one/HIT.wav',sha256=B)
        self.assertEqual(result,{'count':1,'last_index':0,'match':'path_fallback'})
        self.assertEqual(match_history(history_index([event(digest=A)]),path=PATH_A)['count'],0)

    def test_recording_marker_is_reported_as_weaker_evidence(self):
        index=history_index([event(digest=A,recording=R)])
        self.assertEqual(match_history(index,path=PATH_B,sha256=B,recording_id=R)['match'],
                         'recording_id_prefix')
        self.assertEqual(match_history(index,path=PATH_B,sha256=A,recording_id=R)['match'],
                         'content_hash')
        self.assertEqual(match_history(index,path=PATH_B,sha256=B,recording_id='bad')['count'],0)
        only_marker=history_index([event(digest=None,recording=R)])
        self.assertEqual(match_history(only_marker,path=PATH_A,sha256=B,recording_id=C)['count'],0)

    def test_only_added_counted_last_original_index_and_input_unmodified(self):
        events=[event(),event(status='skipped'),{'status':'pending_isolated_a1'},event(),None,event()]
        before=copy.deepcopy(events)
        index=history_index(events)
        result=match_history(index,path=PATH_B,sha256=A)
        self.assertEqual(result,{'count':3,'last_index':5,'match':'content_hash'})
        self.assertEqual(events,before)
        self.assertEqual(history_index(tuple(events)),())

    def test_malformed_and_relative_paths_cannot_create_identity(self):
        index=history_index([event(path='hit.wav',digest='invalid')])
        self.assertEqual(index,())
        self.assertEqual(match_history(index,path='hit.wav',sha256=None)['count'],0)


if __name__=='__main__':
    unittest.main()
