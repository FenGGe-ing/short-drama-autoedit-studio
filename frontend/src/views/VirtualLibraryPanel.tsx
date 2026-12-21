import { useState } from "react";
import { CircleAlert, Download, FolderPlus, LibraryBig, Loader2, RefreshCw, Square, Upload } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ProgressBar } from "@/components/ui/progress";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { Switch } from "@/components/ui/switch";
import { isDesktopHost } from "@/lib/bridge";
import { cn } from "@/lib/utils";
import { ROLE_NAMES, type LibraryRole, type LibraryState } from "@/lib/virtualLibrary";
import type { VirtualLibrary } from "@/store/virtualLibrary";
import { LibraryReview } from "./LibraryReview";

const roles = (["auto", "music", "sfx"] as const).map(value => ({ value, label: ROLE_NAMES[value] }));
const secondary = "text-[12px] leading-relaxed text-[var(--text-secondary)] [overflow-wrap:anywhere]";
const warning = "text-[#92400e] dark:text-[var(--status-warning)]";

function LibraryStatus({ library, state }: { library: VirtualLibrary; state: LibraryState }) {
  const { busy, phase, message, counts, progress, last_scan } = state;
  const { pending, canStop, transferring, notice } = library;
  const failed = /failed|error|失败/i.test(phase);
  const cancelled = /cancel|stopped|停止|取消/i.test(phase);
  const offline = state.roots.filter(root => !root.online).length;
  const records = [
    state.imported && `导入记录 ${state.imported.toLocaleString("zh-CN")} 条`,
    state.bundled_sfx && `随包精选音效 ${state.bundled_sfx.toLocaleString("zh-CN")} 条`,
  ].filter(Boolean).join(" · ");
  const numbers = [
    ["音乐", counts.music], ["音效", counts.sfx], ["待确认", counts.pending], ["匹配参考库", counts.matched],
  ] as const;
  return (
    <div className="space-y-2.5 rounded-[18px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-3.5 py-3">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
        <div role="status" className="min-w-0 flex-1 basis-48 space-y-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[13px] font-medium">
            {busy && <Loader2 aria-hidden className="size-3.5 motion-safe:animate-spin" />}
            <span className={cn((failed || cancelled) && warning)}>
              {busy ? transferring ? "正在处理分析记录" : "正在扫描"
                : failed ? "上次操作失败" : cancelled ? "扫描已停止"
                : !state.roots.length ? "尚未添加目录" : !counts.total ? "暂无素材" : `已记录 ${counts.total.toLocaleString()} 条素材`}
            </span>
            {busy && <span className="tabular-nums text-[var(--text-secondary)]">
              {progress.total ? `${progress.done.toLocaleString()} / ${progress.total.toLocaleString()}` : `已处理 ${progress.done.toLocaleString()} 项`}
            </span>}
          </div>
          {busy && progress.total > 0 && (
            <ProgressBar active size="sm" value={progress.done * 100 / progress.total} />
          )}
          <p className={cn(secondary, failed && warning)} data-selectable="true">
            {(!busy && notice) || message || (busy ? "可以切换页面，进度会继续更新。" : !state.roots.length
              ? "选择一个本机目录，工作台会一并核对子目录。" : failed || cancelled
                ? "检查目录和写入权限后，点击「核对变化」继续。" : "启动时直接读取已有索引，目录有变化时在后台核对。")}
          </p>
        </div>
        {busy ? !transferring && (
          <Button size="sm" disabled={!canStop} onClick={() => library.request("cancel")}>
            <Square aria-hidden />{pending === "cancel" || !canStop ? "正在停止…" : "停止扫描"}
          </Button>
        ) : <LibraryReview library={library} />}
      </div>
      {records && (
        <div className={secondary}>
          <p className="font-medium tabular-nums text-[var(--text-primary)]">{records}</p>
          <p>{!!state.imported && "导入记录不含音频。"}配乐需关联本机音乐目录或手动指定音乐。{!!state.bundled_sfx && "关联后仍保留随包精选音效。"}</p>
        </div>
      )}
      {(state.roots.length > 0 || counts.total > 0) && (
        <>
          <dl className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,6rem),1fr))] gap-2 border-t border-[var(--border-divider)] pt-2.5">
            {numbers.map(([label, count]) => (
              <div key={label} className="min-w-0">
                <dt className={secondary}>{label}</dt>
                <dd className="text-[16px] font-semibold tabular-nums [overflow-wrap:anywhere]">{count.toLocaleString()}</dd>
              </div>
            ))}
          </dl>
          <div className={cn(secondary, "flex flex-wrap gap-x-3 gap-y-1 tabular-nums")}>
            <span>重复副本 {counts.duplicates.toLocaleString()}</span>
            <span className={cn(counts.missing > 0 && warning)}>失联 {counts.missing.toLocaleString()}</span>
            <span className={cn(counts.failed > 0 && warning)}>失败 {counts.failed.toLocaleString()}</span>
            {last_scan && <span className="min-w-0">上次扫描 {last_scan}</span>}
          </div>
        </>
      )}
      {(!busy && (offline > 0 || counts.missing > 0 || counts.failed > 0)) && (
        <p className={cn(secondary, warning)}>
          {offline > 0 && `${offline} 个目录离线，登记已保留。`}
          {offline > 0 || counts.missing > 0 ? "失联素材不会参与选材。恢复连接后请核对变化。" : ""}
          {counts.failed > 0 && "请检查文件能否正常读取，再重新扫描。"}
        </p>
      )}
    </div>
  );
}

function LibraryDirectories({ library, state }: { library: VirtualLibrary; state: LibraryState }) {
  const { disabled, request, pending } = library;
  const [role, setRole] = useState<LibraryRole>("auto");
  const [removing, setRemoving] = useState("");
  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[12.5px] font-medium">目录类型</span>
          <SegmentedControl label="添加目录的类型" size="sm" options={roles} value={role}
            onChange={setRole} disabled={disabled} className="[&_[aria-checked=false]]:text-[var(--text-secondary)]" />
        </div>
        <Button size="sm" variant="primary" disabled={disabled} onClick={() => request("add", { role })}>
          <FolderPlus aria-hidden />{pending === "add" ? "选择目录中…" : "添加目录"}
        </Button>
      </div>
      {state.roots.length > 0 && (
        <>
          <ul aria-label="已登记目录" className="studio-scroll max-h-56 divide-y divide-[var(--border-divider)] overflow-y-auto rounded-[16px] bg-[var(--surface-subtle)] px-3">
            {state.roots.map(root => (
              <li key={root.path} className="flex min-w-0 flex-wrap items-center gap-2 py-2.5">
                <div className="min-w-0 flex-1 basis-48 space-y-1">
                  <p data-selectable="true" className="text-[12.5px] font-medium leading-relaxed [overflow-wrap:anywhere]">{root.path}</p>
                  <div className={cn(secondary, "flex flex-wrap items-center gap-x-2 gap-y-1")}>
                    <Badge tone={root.online ? "success" : "warning"} dot className="px-2 text-[11px]">
                      {root.online ? "在线" : "离线"}
                    </Badge>
                    {ROLE_NAMES[root.role]} · {root.count.toLocaleString()} 条
                  </div>
                </div>
                {removing !== root.path && (
                  <Button size="xs" variant="subtle" disabled={disabled} onClick={() => setRemoving(root.path)}>移除目录</Button>
                )}
                {removing === root.path && (
                  <div className="flex w-full flex-wrap items-center gap-2">
                    <p role="alert" className={cn(secondary, "min-w-0 flex-1 basis-52")}>仅解除这个目录的登记，保留原文件和已有工程引用。</p>
                    <Button size="xs" disabled={pending === "remove"} onClick={() => setRemoving("")}>取消</Button>
                    <Button size="xs" variant="danger" disabled={disabled} onClick={async () => {
                      if (await request("remove", { path: root.path })) setRemoving("");
                    }}>确认移除</Button>
                  </div>
                )}
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" disabled={disabled || !state.enabled} onClick={() => request("scan", { full: false })}>
              <RefreshCw aria-hidden />核对变化
            </Button>
            <Button size="sm" variant="subtle" disabled={disabled || !state.enabled} onClick={() => request("scan", { full: true })}>完整重扫</Button>
            <span className={secondary}>{state.enabled ? "同名替换后可点「核对变化」。完整重扫会重新核验所有文件。" : "开启「优先使用虚拟素材库」后可扫描。"}</span>
          </div>
        </>
      )}
    </div>
  );
}

export function VirtualLibraryPanel({ library }: { library: VirtualLibrary }) {
  const { state, disabled, error, statusError, locked, request, pending, refresh } = library;
  const hasImports = (state?.imported ?? 0) > 0;
  return (
    <StudioGlassCard role="region" aria-labelledby="library-heading" className="min-w-0 space-y-3 px-5 py-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <LibraryBig aria-hidden className="size-4" />
          <h2 id="library-heading" className="text-[14px] font-semibold">虚拟素材库</h2>
          {!isDesktopHost() && <Badge>仅预览</Badge>}
        </div>
        {state && (
          <Switch key={pending === "enable" ? "changing" : "saved"} label="优先使用虚拟素材库"
            checked={pending === "enable" ? !state.enabled : state.enabled}
            onCheckedChange={enabled => request("enable", { enabled })} disabled={disabled} />
        )}
      </div>
      <p className={secondary}>
        添加目录会开启此选项并扫描子目录，文件留在原处。
        {state && (state.enabled
          ? "音乐和音效各自按「虚拟素材库 → 手动指定 → 系统默认」选材。"
          : "当前已关闭，优先使用手动路径，留空时使用系统默认库。")}
      </p>
      {(error || statusError) && (
        <div role="alert" className="flex flex-wrap items-center gap-2 rounded-[14px] bg-[var(--status-danger-bg)] px-3 py-2 text-[12px] text-[#991b1b] dark:text-[var(--status-danger)]">
          <CircleAlert aria-hidden className="size-4" />
          <span className="min-w-0 flex-1 basis-44 [overflow-wrap:anywhere]">{error} {statusError}</span>
          <Button size="xs" disabled={!!pending} onClick={refresh}>刷新状态</Button>
        </div>
      )}
      {locked && <p className={secondary}>任务运行期间暂停修改素材库，仍可查看进度和停止扫描。</p>}
      {!state && !statusError && <p role="status" className={secondary}>正在读取素材库…</p>}
      {state && (
        <>
          <LibraryStatus library={library} state={state} />
          <LibraryDirectories library={library} state={state} />
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-t border-[var(--border-divider)] pt-3">
            <div className="min-w-0 flex-1 basis-52 space-y-0.5">
              <h3 className="text-[12.5px] font-medium">跨电脑复用分析记录</h3>
              <p className={secondary}>
                只交换文件标识和分析信息，不含音频和路径。
                {hasImports && "清除导入记录会保留本机目录、原音频和精选音效。"}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button size="sm" disabled={disabled} onClick={() => request("import")}><Download aria-hidden />导入记录</Button>
              <Button size="sm" disabled={disabled} onClick={() => request("export")}><Upload aria-hidden />导出记录</Button>
              {hasImports && (
                <Button size="sm" variant="subtle" disabled={disabled} onClick={() => request("clear_imports", {})}>
                  清除导入记录
                </Button>
              )}
            </div>
          </div>
        </>
      )}
    </StudioGlassCard>
  );
}
