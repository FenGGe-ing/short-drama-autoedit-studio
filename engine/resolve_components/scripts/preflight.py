"""One local check batch; model output contains bounded, grouped exceptions only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

# The isolated portable runtime does not add the script directory.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from card_coverage import inspect_card_coverage
from plan_timing import inspect_execution_timing
from sound_story import inspect_sound_story
from subtitle_coverage import inspect_subtitle_coverage
from emotion_sfx import audit_plan as audit_emotion_sfx
from native_media_preflight import inspect_native_media_plan
from planning_readiness import inspect_planning_readiness


def inspect_structure(plan,project_registry=None):
    from resolve_edit import (validate_plan,validate_naming_contract,load_project_registry,default_project_registry)
    try:
        # Sound is inspected once separately so pending and errors are retained.
        validate_plan({k: v for k, v in plan.items() if k != 'sound_story'})
        validate_naming_contract(plan,load_project_registry(project_registry or default_project_registry()))
        return {'issues': []}
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {'issues': [{'code': 'plan_structure_invalid', 'message': str(exc)}]}


def compact(report, limit=8):
    counts = Counter((row.get('severity', 'issue'), row['code']) for row in report['issues'])
    groups = []
    for (severity, code), count in sorted(counts.items()):
        first = next(r for r in report['issues'] if r['code'] == code and r.get('severity', 'issue') == severity)
        groups.append({'code': code, 'severity': severity, 'count': count,
                       'first': {k: first[k] for k in ('path', 'at', 'where', 'message') if k in first}})
    return {'status': report['status'], 'issue_count': len(report['issues']),
            'groups': groups[:limit], 'remaining_groups': max(0, len(groups) - limit),
            'next': 'Read only affected rows in the saved report; reuse all valid evidence.' if groups else 'No extra model review requested.'}


def inspect_plan(plan, native_properties=None,project_registry=None):
    # Native build repeats deterministic safeguards; it never needs another
    # model pass or the full source material merely to run these checks.
    structure = inspect_structure(plan,project_registry) if project_registry else inspect_structure(plan)
    timing = inspect_execution_timing(plan, required=True)
    coverage = inspect_card_coverage(plan)
    sound = inspect_sound_story(plan, required=True)
    subtitles = inspect_subtitle_coverage(plan, required=True)
    emotional_sfx = audit_emotion_sfx(plan)
    native_media = inspect_native_media_plan(plan, native_properties)
    checks = {'structure': structure, 'timing': timing, 'coverage': coverage, 'sound': sound,
              'subtitles': subtitles, 'emotional_sfx': emotional_sfx, 'native_media': native_media}
    # The bound review mode can defer honest listening review, while missing
    # selection/timing evidence and false review claims remain hard failures.
    planning = None
    if isinstance(plan, dict) and 'planning_contract' in plan:
        planning = inspect_planning_readiness(plan, required=True, checks=checks)
        checks['planning_readiness'] = planning
    issues = []
    for name, rows, severity in (
        ('structure', structure.get('issues', []), 'error'),
        ('timing', timing.get('issues', []), 'error'),
        ('coverage', coverage.get('issues', []), 'pending'),
        ('sound', sound.get('errors', []), 'error'),
        ('sound', sound.get('pending', []), 'pending'),
        ('subtitles', subtitles.get('issues', []), 'pending'),
        ('emotional_sfx', emotional_sfx.get('errors', []), 'error'),
        ('emotional_sfx', emotional_sfx.get('pending', []), 'pending')):
        issues.extend({**r, 'check': name, 'severity': severity} for r in rows)
    issues.extend({**r, 'check': 'native_media'} for r in native_media['issues'])
    if planning is not None:
        issues.extend({**r, 'check': 'planning_readiness'} for r in planning['issues'])
        # Preserve original check ownership for inherited warnings so they
        # deduplicate against the reports already collected above. New audio
        # assistance findings still reach the batch report and native markers.
        issues.extend({'check': 'planning_readiness', **r, 'severity': 'pending'}
                      for r in planning.get('pending', []))
        if not any(r['code'].startswith('planning_subtitle_') for r in planning['issues']):
            # task-v1 binds cue frames to original source-word IDs directly;
            # the old inherited-cue reference is no longer needed for these.
            issues = [r for r in issues if r['code'] != 'subtitle_script_timing_provenance_missing']
    unique = {}
    for row in issues:
        unique.setdefault(json.dumps(row, sort_keys=True, ensure_ascii=False), row)
    issues = list(unique.values())
    return {'schema_version': 1, 'status': 'invalid' if any(r['severity'] == 'error' for r in issues)
            else 'pending' if issues else 'ready', 'issues': issues, 'checks': checks,
            'meaning': 'Structural preflight; not a full listening or creative quality verdict.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--native-properties', type=Path, help='Separately captured complete native source properties by actual path')
    parser.add_argument('--project-registry',type=Path,help='Verified script-project bindings for historical plans')
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
        native_properties = json.loads(args.native_properties.read_text(encoding='utf-8-sig')) if args.native_properties else None
        report = inspect_plan(plan, native_properties,args.project_registry)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        report = {'status': 'invalid', 'issues': [{'code': 'preflight_input_invalid', 'severity': 'error', 'message': str(exc)}]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({**compact(report), 'report': str(args.report.resolve())}, ensure_ascii=False))
    return 2 if report['status'] == 'invalid' else 0


if __name__ == '__main__':
    raise SystemExit(main())
