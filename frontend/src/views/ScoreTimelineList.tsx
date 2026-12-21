import { useId, useRef } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { ScoreContext } from "@/lib/scoreWorkspace";
import { cn } from "@/lib/utils";
import { ScoreCheckbox } from "./ScoreCheckbox";
import { ScoreSourceMark } from "./ScoreSourceMark";

type ScoreTimelineListProps = {
  timelines: ScoreContext["timelines"];
  currentTimelineId: string | null;
  sourceMarks: ReadonlyMap<string, string>;
  selectedIds: string[];
  onSelectionChange: (ids: string[]) => void;
  disabled: boolean;
  busy: boolean;
};

export function ScoreTimelineList({
  timelines,
  currentTimelineId,
  sourceMarks,
  selectedIds,
  onSelectionChange,
  disabled,
  busy,
}: ScoreTimelineListProps) {
  const groupId = useId();
  const anchorId = useRef<string | null>(null);
  const ids = timelines.map(({ id }) => id);
  const selected = new Set(selectedIds);
  const selectedCount = ids.filter((id) => selected.has(id)).length;
  const locked = disabled || busy;
  function toggleTimeline(index: number, extend: boolean) {
    const id = ids[index];
    const next = new Set(selected);
    if (extend) {
      const anchor = ids.findIndex((item) => item === anchorId.current);
      const start = anchor < 0 ? index : Math.min(anchor, index);
      const end = anchor < 0 ? index : Math.max(anchor, index);
      for (const rangeId of ids.slice(start, end + 1)) next.add(rangeId);
    } else {
      anchorId.current = id;
      if (next.has(id)) next.delete(id);
      else next.add(id);
    }
    onSelectionChange(ids.filter((item) => next.has(item)));
  }

  return (
    <div role="group" aria-labelledby={`${groupId}-title`} aria-describedby={`${groupId}-hint`}
      className="min-w-0 space-y-2">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
          <h3 id={`${groupId}-title`} className="text-[13px] font-semibold">源时间线</h3>
          <p role="status" className="text-[12px] tabular-nums text-[var(--text-muted)]">已选 {selectedCount} / {timelines.length} 条</p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button size="xs" variant="subtle" disabled={locked || selectedCount === ids.length}
            onClick={() => onSelectionChange(ids)}>全选</Button>
          <Button size="xs" variant="subtle" disabled={locked || selectedCount === 0}
            onClick={() => onSelectionChange([])}>取消全选</Button>
        </div>
      </div>
      <ul className="studio-scroll max-h-[252px] min-w-0 space-y-1 overflow-x-hidden overflow-y-auto overscroll-contain rounded-[16px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-1.5">
        {timelines.map(({ id, name }, index) => {
          const checked = selected.has(id);
          return (
            <li key={id}>
              <ScoreCheckbox title={`${name}\n源时间线 ID ${id}`} checked={checked} disabled={locked}
                aria-keyshortcuts="Shift+Space"
                onChange={(event) => toggleTimeline(index, event.nativeEvent instanceof MouseEvent && event.nativeEvent.shiftKey)}
                onKeyDown={(event) => {
                  if (event.key === " " && event.shiftKey) {
                    event.preventDefault();
                    if (!event.repeat) toggleTimeline(index, true);
                  }
                }}
                className={cn(
                  "min-h-9 gap-2.5 rounded-[11px] border px-2.5 py-1.5",
                  checked ? "border-[var(--status-running-border)] bg-[var(--status-running-bg)]" : "border-transparent",
                  !checked && !locked && "hover:bg-[var(--surface-hover)]",
                )}>
                <span className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span className="min-w-0 [overflow-wrap:anywhere]">{name}</span>
                  <ScoreSourceMark id={id} code={sourceMarks.get(id)} />
                  {id === currentTimelineId && <Badge className="whitespace-nowrap">{busy ? "任务前打开" : "当前打开"}</Badge>}
                </span>
              </ScoreCheckbox>
            </li>
          );
        })}
      </ul>
      <p id={`${groupId}-hint`} className="text-[12px] text-[var(--text-muted)] [overflow-wrap:anywhere]">按住 Shift 点击，或按 Shift + 空格连续加选。</p>
    </div>
  );
}
