import { useLayoutEffect, useMemo, useState } from "react";
import { bridge } from "@/lib/bridge";
import type { useTaskActivity } from "./taskActivity";
import type { Timeline, TimelineDetails, WorkspaceOverview } from "@/lib/subtitleWorkspace";

type Batch = { project: string; revision: string; rows: Map<string, Timeline> };

function validTracks(row: Timeline) {
  return row.details_loaded !== false && Array.isArray(row.audio_tracks) && row.audio_tracks.every(track =>
    Number.isInteger(track?.index) && track.index > 0 && typeof track.enabled === "boolean" &&
    Number.isFinite(track.clip_count) && track.clip_count >= 0);
}

function verifiedRows(data: TimelineDetails, project: string, revision: string, missing: Timeline[]) {
  if (data?.project_id !== project || data.catalog_revision !== revision || !Array.isArray(data.timelines) ||
      data.timelines.length !== missing.length) return;
  const rows = new Map(data.timelines.map(row => [row.id, row]));
  if (missing.every(({ id, name }) => {
    const row = rows.get(id);
    return row && row.name === name && validTracks(row);
  })) return rows;
}

// Keep the last revision only. Enrich the display separately from the catalog used to revalidate scripts.
export function useTimelineDetails(catalog: WorkspaceOverview | undefined, selected: string[], enabled: boolean,
  readCatalog: ReturnType<typeof useTaskActivity>["readCatalog"]) {
  const [cache, setCache] = useState<Batch>();
  const [detailsError, setDetailsError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const overview = useMemo(() => {
    if (!catalog || !cache || catalog.project_id !== cache.project || catalog.catalog_revision !== cache.revision) return catalog;
    return { ...catalog, timelines: catalog.timelines.map(row => {
      const known = cache.rows.get(row.id);
      return known && known.name === row.name && row.details_loaded === false ? { ...row,
        audio_tracks: known.audio_tracks, fps: known.fps, details_loaded: true } : row;
    }) };
  }, [catalog, cache]);
  const chosen = useMemo(() => {
    const ids = new Set(selected);
    return overview?.timelines.filter(row => ids.has(row.id)) ?? [];
  }, [overview, selected]);
  const missing = useMemo(() => chosen.filter(row => row.details_loaded === false), [chosen]);
  const availableTracks = useMemo(() => missing.length ? [] : chosen[0]?.audio_tracks?.filter(track =>
    track.enabled && track.clip_count > 0 && chosen.every(row =>
      row.audio_tracks?.some(item => item.index === track.index && item.enabled && item.clip_count > 0))) ?? [], [chosen, missing]);

  useLayoutEffect(() => {
    setDetailsError("");
    if (!enabled || !catalog || !missing.length) return;
    const { project_id: project, catalog_revision: revision } = catalog;
    if (!revision) {
      setDetailsError("时间线版本缺失，请刷新时间线。");
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const response = await readCatalog(() => bridge.subtitle_workspace?.("timeline_details", {
          project_id: project, catalog_revision: revision, timelines: missing.map(row => row.id),
        }));
        if (cancelled) return;
        if (!response?.ok) throw new Error(response?.error || "读取音轨失败。");
        const rows = verifiedRows(response.data as TimelineDetails, project, revision, missing);
        if (!rows) throw new Error("音轨信息与当前时间线不符，请刷新时间线。");
        setCache(current => {
          const known = current?.project === project && current.revision === revision ? current.rows : [];
          return { project, revision, rows: new Map([...known, ...rows]) };
        });
      } catch (issue) {
        if (!cancelled) setDetailsError(issue instanceof Error ? issue.message : "读取音轨失败，请重试。");
      }
    }, 150);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [catalog, enabled, missing, attempt, readCatalog]);

  return {
    overview, availableTracks, detailsError,
    detailsPending: enabled && !!missing.length && !detailsError,
    retryDetails: () => setAttempt(current => current + 1),
  };
}
