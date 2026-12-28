interface Catalog {
  project_id: string | null;
  catalog_revision?: string;
  current_timeline: string | null;
  timelines: { id: string; name: string; details_loaded?: boolean }[];
}

// Never match by display name. The same label (or even the same timeline ID) can occur in another project.
export function reconcileCatalog(next: Catalog, previousProject: string | null, previousIds: string[]) {
  if (!next?.project_id?.trim() || !Array.isArray(next.timelines) ||
      (next.catalog_revision !== undefined && !next.catalog_revision.trim())) {
    throw new Error("无法确认达芬奇工程，请打开工程后刷新时间线。");
  }
  const ids = new Set<string>();
  for (const row of next.timelines) {
    if (!row?.id?.trim() || !row.name?.trim() || ids.has(row.id) ||
        (row.details_loaded === false && !next.catalog_revision)) {
      throw new Error("时间线标识重复或信息不完整，请刷新时间线。");
    }
    ids.add(row.id);
  }
  const changed = next.project_id !== previousProject;
  const selected = changed
    ? (next.current_timeline && ids.has(next.current_timeline) ? [next.current_timeline] : [])
    : previousIds.filter(id => ids.has(id));
  const notice = changed
    ? (previousProject ? "达芬奇工程已切换，请核对当前选择。" : "")
    : selected.length < previousIds.length ? "部分已选时间线已不在工程中，请核对当前选择。" : "";
  return { ids, changed, selected, notice };
}
