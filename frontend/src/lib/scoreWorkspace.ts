import type { AnalysisMode } from "./types";

export type ScoreTimeline = { id: string; name: string; episode?: number | null; kit_output?: boolean };

export interface ScoreContext {
  project_id: string | null;
  catalog_revision?: string;
  project_name: string | null;
  current_timeline: string | null;
  timelines: ScoreTimeline[];
}

export interface ScoreResult {
  project_id: string;
  source_timeline_id: string;
  timeline_id: string;
  timeline_name: string;
  music_songs?: number;
  music_clips: number;
  sound_effects: number;
  music_note?: string;
  sfx_note?: string;
}

export type ScoreJobState = "queued" | "running" | "completed" | "partial" | "cancelled" | "failed";

export interface ScoreItem {
  source_timeline_id: string;
  source_timeline_name: string;
  state: "pending" | "queued" | "running" | "completed" | "cancelled" | "failed" | "skipped";
  started_at_ms?: number;
  elapsed_seconds?: number;
  model_detail?: string;
  error?: string | null;
  result?: ScoreResult | null;
}

export interface ScoreJob {
  job_id: string;
  project_id?: string;
  source_timeline_id?: string;
  include_music?: boolean;
  include_sfx?: boolean;
  analysis_mode?: AnalysisMode;
  state: ScoreJobState;
  stage?: string;
  progress?: number;
  window_progress?: { phase: "sfx" | "music"; done: number; total: number; started_at_ms?: number };
  message?: string;
  error?: string | null;
  warnings?: string[];
  result?: ScoreResult | null;
  items?: ScoreItem[];
  log_lines: string[];
  next_after: number;
  has_more: boolean;
  cancel_requested: boolean;
}

interface ScoreActions {
  context: ScoreContext;
  start: ScoreJob;
  status: ScoreJob | null;
  cancel: ScoreJob;
}

type ScorePayload = {
  refresh?: boolean;
  installation?: string;
  resolve_home?: string;
  project_id?: string;
  timeline_id?: string;
  timeline_ids?: string[];
  timeline_names?: Record<string, string>;
  include_music?: boolean;
  include_sfx?: boolean;
  analysis_mode?: AnalysisMode;
  script?: string;
  music_file?: string;
  sfx_file?: string;
  model_profile_file?: string;
  cache_root?: string;
  job_id?: string;
  after?: number;
};

export type ScoreResponse<T> = { busy: boolean; active_job_id: string | null; status_unknown?: boolean } & (
  { ok: true; data: T } | { ok: false; error: string }
);

export type RequestScoreWorkspace = <Action extends keyof ScoreActions>(
  action: Action,
  payload?: ScorePayload,
) => Promise<ScoreResponse<ScoreActions[Action]>>;

function shortSourceId(id: string) {
  return id.length > 14 ? `${id.slice(0, 6)}…${id.slice(-6)}` : id;
}

export function scoreSourceMarks(timelines: readonly ScoreTimeline[]) {
  const byName = new Map<string, Set<string>>();
  for (const { id, name } of timelines) {
    const label = name.trim();
    if (!label) continue;
    const ids = byName.get(label) ?? new Set<string>();
    ids.add(id);
    byName.set(label, ids);
  }

  const duplicates = new Set<string>();
  const fullIds = new Set<string>();
  for (const ids of byName.values()) {
    if (ids.size < 2) continue;
    const collision = new Set([...ids].map(shortSourceId)).size < ids.size;
    for (const id of ids) {
      duplicates.add(id);
      if (collision) fullIds.add(id);
    }
  }
  return new Map([...duplicates].map((id) => [id, fullIds.has(id) ? id : shortSourceId(id)]));
}
