import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, ListChecks } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { basenameFromPath } from "@/lib/utils";
import { REVIEW_LIMIT, ROLE_NAMES, reviewSource, type LibraryKind, type ReviewItem } from "@/lib/virtualLibrary";
import type { VirtualLibrary } from "@/store/virtualLibrary";

type Page = { offset: number; total: number; items: ReviewItem[] };

export function LibraryReview({ library }: { library: VirtualLibrary }) {
  const { request, state, disabled, statusError, error, pending, refresh } = library;
  const [page, setPage] = useState<Page | null>(null);
  const [problem, setProblem] = useState("");
  const revision = useRef(0);
  const list = useRef<HTMLUListElement>(null);
  useEffect(() => () => { revision.current++; }, []);

  async function load(offset: number) {
    const current = ++revision.current;
    setProblem("");
    const result = await request("review", { offset, limit: REVIEW_LIMIT });
    if (!result || current !== revision.current) return;
    const { items, total } = result;
    if (!Array.isArray(items) || typeof total !== "number" || !Number.isSafeInteger(total) || total < 0 ||
      !items.every(item => item && typeof item.path === "string" && item.path && typeof item.source === "string")) {
      setProblem("未能读取分类明细，请重试。");
      return;
    }
    // Another confirmation can have removed the final item on this page.
    if (offset > 0 && offset >= total) {
      await load(Math.max(0, Math.ceil(total / REVIEW_LIMIT) - 1) * REVIEW_LIMIT);
      return;
    }
    if (!items.length && total > 0) {
      setProblem("待确认列表已变化，请刷新。");
      return;
    }
    if (list.current && offset !== page?.offset) list.current.scrollTop = 0;
    setPage({ offset, items, total });
  }

  async function classify(path: string, kind: LibraryKind) {
    const current = revision.current;
    const result = await request("classify", { path, kind });
    if (!result || current !== revision.current) return;
    const offset = page?.offset ?? 0;
    // Invalidate the old row even when the subsequent page read fails.
    setPage(null);
    if (!result.state?.busy) await load(result.state?.counts.pending === offset ? Math.max(0, offset - REVIEW_LIMIT) : offset);
  }

  return (
    <Sheet onOpenChange={open => {
      if (open) void load(0);
      else { revision.current++; setPage(null); setProblem(""); }
    }}>
      <SheetTrigger asChild>
        <Button size="sm" disabled={disabled || !state?.counts.pending}>
          <ListChecks aria-hidden />人工分类{state?.counts.pending ? `（${state.counts.pending}）` : ""}
        </Button>
      </SheetTrigger>
      <SheetContent className="max-w-[min(520px,calc(100vw-24px))] gap-3">
        <div className="space-y-1 pr-9">
          <SheetTitle>待确认素材</SheetTitle>
          <SheetDescription>按实际用途分类。忽略后不参与选材，原文件仍在原处。</SheetDescription>
        </div>
        {(problem || statusError || error) && (
          <p role="alert" className="text-[12px] text-[#991b1b] [overflow-wrap:anywhere] dark:text-[var(--status-danger)]">
            {problem || error || statusError}
          </p>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--text-secondary)]">
          <span role="status">{state?.busy ? "素材库更新中，请稍后刷新。" : pending === "classify" ? "正在保存分类…"
            : pending === "review" ? "正在读取…" : !page ? "请刷新待确认列表" : !page.total ? "暂无待确认素材"
            : `第 ${page.offset + 1}–${page.offset + page.items.length} 条，共 ${page.total} 条`}</span>
          <Button size="xs" variant="subtle" disabled={!statusError && disabled}
            onClick={() => statusError ? refresh() : load(page?.offset ?? 0)}>{statusError ? "刷新状态" : "刷新列表"}</Button>
        </div>
        <ul ref={list} aria-label="待确认列表" className="studio-scroll min-h-0 flex-1 space-y-2 overflow-y-auto pr-1">
          {page?.items.map(item => (
            <li key={item.path} className="min-w-0 space-y-1.5 rounded-[16px] bg-[var(--surface-subtle)] px-3 py-2.5">
              <p data-selectable="true" className="text-[13px] font-medium [overflow-wrap:anywhere]">{basenameFromPath(item.path)}</p>
              <p data-selectable="true" className="text-[12px] leading-relaxed text-[var(--text-secondary)] [overflow-wrap:anywhere]">{item.path}</p>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[12px] text-[var(--text-secondary)] [overflow-wrap:anywhere]">
                  {item.kind === "music" || item.kind === "sfx" ? `建议${ROLE_NAMES[item.kind]}` : "未分类"} · {reviewSource(item.source)}
                </span>
                <div role="group" aria-label={item.path} className="flex flex-wrap gap-1.5">
                  {(["music", "sfx", "ignore"] as const).map(kind => (
                    <Button key={kind} variant={kind === "ignore" ? "subtle" : "glass"} size="xs"
                      disabled={disabled || !!problem} onClick={() => classify(item.path, kind)}>
                      {kind === "ignore" ? "忽略" : ROLE_NAMES[kind]}
                    </Button>
                  ))}
                </div>
              </div>
            </li>
          ))}
        </ul>
        {page && page.total > REVIEW_LIMIT && (
          <div className="flex justify-between gap-2">
            <Button size="sm" disabled={disabled || page.offset === 0} onClick={() => load(Math.max(0, page.offset - REVIEW_LIMIT))}>
              <ChevronLeft aria-hidden />上一页
            </Button>
            <Button size="sm" disabled={disabled || page.offset + page.items.length >= page.total}
              onClick={() => load(page.offset + REVIEW_LIMIT)}>下一页<ChevronRight aria-hidden />
            </Button>
          </div>
        )}
      </SheetContent>
    </Sheet>
  );
}
