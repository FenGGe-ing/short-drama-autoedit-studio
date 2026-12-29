export type SubtitleAction = "overview" | "timeline_details" | "parse_script" | "start" | "poll" | "recent" |
  "commit" | "retry" | "cancel" | "cues" | "save_cue" | "adjust_tail" | "thumb" | "acknowledge_save";
export type SubtitleMode = "subtitles" | "endframe" | "pipeline";
export type WriteStage = "subtitle" | "endframe";

export interface SubtitleResponse {
  ok: boolean;
  busy: boolean;
  data?: unknown;
  error?: string;
}

export interface Timeline {
  id: string;
  name: string;
  fps: number | null;
  details_loaded?: boolean;
  episode: number | null;
  kit_output: boolean;
  audio_tracks: { index: number; name: string; enabled: boolean; clip_count: number }[];
}

export interface SaveLock {
  project_id: string;
  source_timeline_id: string;
  timeline_id: string;
  job_id: string;
  stage: WriteStage;
  related_timeline_ids?: string[];
  message: string;
}

export type SaveIdentity = Omit<SaveLock, "message" | "related_timeline_ids">;

export interface SaveSnapshot {
  save_unconfirmed_locks?: SaveLock[];
}

export interface WorkspaceOverview extends SaveSnapshot {
  project_id: string;
  catalog_revision?: string;
  project_name: string;
  timelines: Timeline[];
  current_timeline: string | null;
  presets: string[];
  fallback: string | null;
  fallback_ready: boolean;
}

export type TimelineDetails = Pick<WorkspaceOverview, "project_id" | "timelines"> & { catalog_revision: string };

export interface WorkspaceScript {
  id: string;
  filename: string;
  episodes: { key: string; title: string }[];
  mapping: Record<string, string>;
}

export interface Cue {
  cue_idx: number;
  text: string;
  start_frame: number;
  end_frame: number;
  flags: { code: string; level: string; detail?: string; message?: string; script_text?: string }[];
}

export interface CueList {
  cues: Cue[];
  revision: number;
  fps: number;
}

export interface TailPreview {
  thumbnail_ready?: boolean;
  frame_offset?: number;
  freeze_duration?: number;
  warnings?: string[];
  frame_probe?: { checked?: boolean; black_frame_warning?: boolean; recommended_offset?: number };
}

interface SavedTimeline {
  timeline_id?: string;
  timeline_name?: string;
  restore_warning?: string;
}

export interface SubtitleEpisode {
  ep_key: string;
  timeline_id: string;
  timeline_name: string;
  fps: number;
  status: string;
  error?: string;
  audit: { warn_count?: number; error_count?: number };
  plan: {
    endframe: TailPreview;
    subtitle?: {
      warnings?: string[];
      script_review?: { episode: string | null; lines: number; preserved: number; corrected: number };
    };
  };
  result: {
    save_unconfirmed?: { stage: WriteStage; timeline_id: string; timeline_name: string; message: string };
    save_acknowledged?: SaveIdentity & { acknowledged_at: string; evidence: { stage: WriteStage; timeline_id: string; timeline_name: string; message: string } };
    subtitle?: SavedTimeline & { written_cues?: number; skipped_error_cues?: number; review_markers?: number };
    endframe?: SavedTimeline;
  };
  can_edit_subtitle: boolean;
  can_commit_subtitle: boolean;
  can_retry_endframe: boolean;
  subtitle_writeback: { writable_cues: number | null; skipped_error_cues: number | null };
}

export interface SubtitleJobSummary {
  job_id: string;
  kind: SubtitleMode;
  status: string;
  project_name?: string;
  created_at?: number;
}

export interface SubtitleJob extends SubtitleJobSummary, SaveSnapshot {
  project_id?: string;
  episodes: SubtitleEpisode[];
}

export interface SubtitleEvent {
  seq: number;
  ep_key?: string;
  message?: string;
}

export interface WorkspaceForm {
  mode: SubtitleMode;
  scriptPath: string;
  script?: WorkspaceScript;
  mapping: Record<string, string>;
  tailPath: string;
  track: string;
  preset: string;
  preRoll: string;
  autoWrite: boolean;
  separateVoice: boolean;
}

export const SUBTITLE_MODES: { value: SubtitleMode; label: string }[] = [
  { value: "subtitles", label: "仅字幕" },
  { value: "endframe", label: "仅尾帧" },
  { value: "pipeline", label: "字幕＋尾帧" },
];

export const SUBTITLE_STATES: Record<string, string> = {
  pending: "等待开始", queued: "等待处理", running: "制作中", preparing: "准备中",
  committing: "正在写入", review: "待复核 / 写入", completed: "已完成", failed: "失败", cancelled: "已停止",
};
