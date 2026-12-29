import type { SaveIdentity, SaveLock, SaveSnapshot, SubtitleAction, SubtitleEpisode, SubtitleJob } from "@/lib/subtitleWorkspace";

export const lockError = "无法核实保存保护记录，请刷新时间线后再操作。";
const reason = "保存结果待人工确认，请先在达芬奇中核对，勿重复写入。";

export function lockKey(lock: SaveIdentity) {
  return JSON.stringify([lock.project_id, lock.source_timeline_id, lock.timeline_id, lock.job_id, lock.stage]);
}

function valid(lock: SaveIdentity) {
  return lock && [lock.project_id, lock.source_timeline_id, lock.timeline_id, lock.job_id].every(
    id => typeof id === "string" && id.trim()) &&
    (lock.stage === "subtitle" || lock.stage === "endframe");
}

export function acknowledged(job: SubtitleJob, item: SubtitleEpisode) {
  const ack = item.result?.save_acknowledged;
  return item.status === "cancelled" && ack && valid(ack) && ack.job_id === job.job_id &&
    ack.project_id === job.project_id && ack.source_timeline_id === item.timeline_id &&
    ack.evidence?.stage === ack.stage && ack.evidence.timeline_id === ack.timeline_id &&
    typeof ack.evidence.timeline_name === "string" && typeof ack.evidence.message === "string" &&
    typeof ack.acknowledged_at === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)$/.test(ack.acknowledged_at) &&
    Number.isFinite(Date.parse(ack.acknowledged_at)) ? ack : undefined;
}

export function matchesPending(lock: SaveLock, job: SubtitleJob, item: SubtitleEpisode) {
  const pending = item.result?.save_unconfirmed;
  return lock.job_id === job.job_id && lock.project_id === job.project_id &&
    lock.source_timeline_id === item.timeline_id && pending?.timeline_id === lock.timeline_id &&
    pending.stage === lock.stage && !acknowledged(job, item);
}

function relatedIds(item: SubtitleEpisode) {
  return [item.timeline_id, item.result?.subtitle?.timeline_id, item.result?.endframe?.timeline_id]
    .filter((id): id is string => !!id);
}

function validRow(row: SaveLock) {
  const related = row?.related_timeline_ids;
  return valid(row) && typeof row.message === "string" && !!row.message.trim() && (related === undefined ||
    (Array.isArray(related) && related.every(id => typeof id === "string" && id.trim())));
}

// A pipeline's actual tail source can be the already written subtitle copy.
// Older snapshots may lack this optional field; never shrink a known lock.
function extendLock(locks: Map<string, SaveLock>, key: string, ids?: string[]) {
  const row = locks.get(key);
  if (!row || !ids?.length) return;
  const related = new Set([...row.related_timeline_ids ?? [], ...ids]);
  related.delete(row.source_timeline_id);
  related.delete(row.timeline_id);
  if (related.size) locks.set(key, { ...row, related_timeline_ids: [...related] });
}

export interface SaveGuard {
  job?: SubtitleJob;
  locks: SaveLock[];
  // The global rows omit ep_key. Remember it once the original job is opened.
  originals: Map<string, string>;
  // Terminal evidence is immutable. A later stale poll must not revive retry.
  reviewed: Map<string, string>;
  live: SaveLock[];
  // Older hosts have no global snapshot. Keep their observed timeline protection
  // separate; never let a legacy response replace a persistent lock list.
  legacy: Map<string, { project?: string; ids: Set<string> }>;
  persistent: boolean;
  invalid: boolean;
}

export function initialGuard(): SaveGuard {
  return { locks: [], live: [], originals: new Map(), reviewed: new Map(), legacy: new Map(), persistent: false, invalid: false };
}

export function withSnapshot(previous: SaveGuard, data: SaveSnapshot, job?: SubtitleJob): SaveGuard {
  const rows = data?.save_unconfirmed_locks;
  if (data && rows === undefined && job?.save_unconfirmed_locks === undefined && !previous.persistent && !previous.invalid) {
    if (!job) return previous;
    const legacy = new Map(previous.legacy);
    const ids = new Set<string>();
    for (const item of job.episodes) {
      if (!item.result?.save_unconfirmed || acknowledged(job, item)) continue;
      for (const id of [item.timeline_id, item.result.save_unconfirmed.timeline_id,
        item.result.subtitle?.timeline_id, item.result.endframe?.timeline_id]) if (id) ids.add(id);
    }
    if (ids.size) legacy.set(job.job_id, { project: job.project_id, ids });
    else legacy.delete(job.job_id);
    return { ...previous, job, legacy };
  }
  const invalid = { ...previous, invalid: true };
  if (!Array.isArray(rows) || !rows.every(validRow)) return invalid;
  const locks = new Map(rows.map(row => [lockKey(row), row]));
  if (locks.size !== rows.length) return invalid;
  const originals = new Map(previous.originals);
  const reviewed = new Map(previous.reviewed);
  const confirmed = new Set<string>();
  if (job) {
    const nested = job.save_unconfirmed_locks;
    if (typeof job.project_id !== "string" || !job.project_id.trim() || !Array.isArray(job.episodes) ||
        !Array.isArray(nested) || nested.length !== rows.length || !nested.every(validRow) ||
        new Set(nested.map(lockKey)).size !== rows.length || !nested.every(lock => locks.has(lockKey(lock)))) return invalid;
    for (const row of nested) extendLock(locks, lockKey(row), row.related_timeline_ids);
    for (const item of job.episodes) {
      if (typeof item.timeline_id !== "string" || !item.timeline_id.trim()) return invalid;
      const ack = acknowledged(job, item);
      const episodeKey = JSON.stringify([job.job_id, item.ep_key]);
      const terminal = reviewed.get(episodeKey);
      if (terminal && (!ack || terminal !== lockKey(ack))) return invalid;
      if (ack) {
        const key = lockKey(ack);
        const original = originals.get(key);
        if (locks.has(key) || confirmed.has(key) || (original && original !== item.ep_key) ||
            previous.locks.some(row => row.job_id === job.job_id && lockKey(row) !== key &&
              originals.get(lockKey(row)) === item.ep_key)) return invalid;
        reviewed.set(episodeKey, key);
        confirmed.add(key);
        originals.delete(key);
      } else if (item.result?.save_unconfirmed) {
        const row = rows.find(row => matchesPending(row, job, item));
        if (!row) return invalid;
        const key = lockKey(row);
        const original = originals.get(key);
        if (original && original !== item.ep_key) return invalid;
        originals.set(key, item.ep_key);
        extendLock(locks, key, relatedIds(item));
      }
    }
  }
  // A missing row is not proof that the save succeeded or was reviewed. Re-read
  // its original job before releasing that exact protection (including lost ACKs).
  for (const lock of previous.locks) {
    const key = lockKey(lock);
    if (locks.has(key)) extendLock(locks, key, lock.related_timeline_ids);
    else if (!confirmed.has(key)) locks.set(key, lock);
  }
  const live = rows.map(row => locks.get(lockKey(row))!);
  return { job: job ?? previous.job, locks: [...locks.values()], live, originals, reviewed,
    persistent: true, legacy: new Map(), invalid: false };
}

export function blockedTimeline(guard: SaveGuard, project: string | undefined, id: string) {
  return guard.locks.some(lock => lock.project_id === project && (lock.source_timeline_id === id ||
    lock.timeline_id === id || lock.related_timeline_ids?.includes(id))) || [...guard.legacy.values()].some(
    row => (!row.project || row.project === project) && row.ids.has(id));
}

export function blockedEpisode(guard: SaveGuard, job: SubtitleJob, item: SubtitleEpisode) {
  return !!(item.result?.save_unconfirmed || item.result?.save_acknowledged ||
    (job.project_id && relatedIds(item).some(id => blockedTimeline(guard, job.project_id, id))));
}

// Recheck at dispatch so stale buttons, forced writes and implicit batches cannot
// sidestep a newer snapshot. Never silently change a submitted batch.
export function checkSaveLocks(guard: SaveGuard, action: SubtitleAction, payload?: object) {
  const request = payload as { job_id?: string; episode?: string; episodes?: string[];
    project_id?: string; auto_write?: boolean; timelines?: string[] } | undefined;
  if (action === "start" && request?.auto_write) {
    const ids = request.timelines;
    if (guard.invalid || (guard.persistent && !request.project_id)) throw new Error(lockError);
    if (!ids?.length || ids.some(id => blockedTimeline(guard, request.project_id, id))) throw new Error(reason);
  }
  if (!["commit", "retry", "adjust_tail", "save_cue"].includes(action)) return;
  if (guard.invalid) throw new Error(lockError);
  const job = guard.job;
  if (!job || job.job_id !== request?.job_id) throw new Error("任务已切换，请重新核对。");
  const keys = action === "commit" ? request.episodes : [request.episode];
  if (!keys?.length || keys.some(key => {
    const item = job.episodes.find(row => row.ep_key === key);
    return !item || blockedEpisode(guard, job, item);
  })) throw new Error(reason);
}
