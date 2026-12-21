export type ScriptScope = "score" | "subtitle";
export type ScriptField = "score-script" | "workspace-script";
export const SCRIPT_PATH_EVENT = "autoedit-script-path";
export const SCRIPT_FORMAT_ERROR = "请提供一个 .docx 或 .txt 剧本的完整路径。";

type Project = { scope: ScriptScope; project_id: string };
export type RequestWorkspaceScript = (...args:
  | ["get", Project]
  | ["set", Project & { path: string }]
) => Promise<{ ok: boolean; path: string; exists: boolean; error?: string }>;

export function cleanScriptPath(value: string) {
  const path = value.trim();
  return path.startsWith('"') && path.endsWith('"') ? path.slice(1, -1).trim() : path;
}

export function validScriptPath(path: string) {
  return /^(?:[A-Za-z]:[\\/]|[\\/]{2}[^\\/]+[\\/][^\\/]+[\\/])/.test(path) &&
    /[\\/][^\\/]+\.(?:docx|txt)$/i.test(path) && !/[\x00-\x1f"<>|*]/.test(path);
}
