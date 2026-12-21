import { useEffect, useRef, useState } from "react";
import { Cloud, FileText, Film, FolderOutput, Hash, Type } from "lucide-react";
import { AnalysisModeControl } from "@/components/ui/analysis-mode";
import { Input } from "@/components/ui/input";
import { PathField } from "@/components/ui/path-field";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import { API_DATA_NOTICE, apiModelSummary } from "@/lib/modelApi";
import { librarySource, type LibraryState } from "@/lib/virtualLibrary";
import { useAppStore } from "@/store/appStore";

export function NewJobView({ library }: { library: LibraryState | null }) {
  const { values, setField, validationSignal, runtime, environment, setActiveView } = useAppStore();
  const locked = runtime.busy;

  const epInputRef = useRef<HTMLInputElement | null>(null);
  const [epErrorHighlight, setEpErrorHighlight] = useState(false);

  const isEpValidationTarget =
    validationSignal.field === "episode_selection" && validationSignal.nonce > 0;
  useEffect(() => {
    if (!isEpValidationTarget) return;
    setEpErrorHighlight(true);
    epInputRef.current?.focus();
    epInputRef.current?.dispatchEvent(new Event("invalid"));
    const timer = window.setTimeout(() => setEpErrorHighlight(false), 1200);
    return () => window.clearTimeout(timer);
  }, [isEpValidationTarget, validationSignal.nonce]);

  return (
    <div className="mx-auto w-full max-w-[880px] space-y-4 pb-2">
      {/* View Header */}
      <div className="space-y-1">
        <h1 className="text-[19px] font-semibold tracking-[-0.02em] text-[var(--text-primary)]">
          新建剪辑
        </h1>
        <p className="text-[12.5px] text-[var(--text-secondary)]">
          根据剧本和分集素材自动生成 DaVinci Resolve 工程，支持将文件或文件夹直接拖入下方路径框。
        </p>
        {environment.modelApi?.invalid ? (
          <p role="alert" className="text-[12.5px] font-medium text-[var(--text-primary)]">
            模型设置异常，请在「环境与高级」重新填写 API 配置或清除密钥。
          </p>
        ) : environment.modelApi?.enabled && (
          <p className="flex items-start gap-1.5 text-[12px] leading-relaxed text-[var(--text-secondary)]">
            <Cloud aria-hidden className="mt-0.5 size-4 shrink-0" />
            <span className="min-w-0 [overflow-wrap:anywhere]">
              API · {apiModelSummary(environment.modelApi)}。{API_DATA_NOTICE}
            </span>
          </p>
        )}
      </div>

      {/* Card 1: Core Task Inputs */}
      <StudioGlassCard role="region" aria-label="剪辑设置" className="space-y-4 p-5">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <label
                htmlFor="field-title"
                className="text-[13px] font-medium text-[var(--text-primary)]"
              >
                剧名
              </label>
              <span className="rounded-full bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11px] text-[var(--text-muted)]">
                选填
              </span>
            </div>
            <Input
              id="field-title"
              value={values.title}
              disabled={locked}
              placeholder="留空则默认使用剧本文件名"
              leadingIcon={<Type className="h-3.5 w-3.5" />}
              onValueChange={(title) => setField("title", title)}
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <label
                htmlFor="field-episode-selection"
                className="text-[13px] font-medium text-[var(--text-primary)]"
              >
                集数
              </label>
              <span className="text-[11px] font-medium text-[var(--text-muted)]">必填</span>
            </div>
            <div
              className={cn("rounded-full", epErrorHighlight && "outline-2 outline-offset-2 outline-[var(--status-danger-border)]")}
            >
              <Input
                ref={epInputRef}
                id="field-episode-selection"
                value={values.episode_selection}
                disabled={locked}
                placeholder="例 1-5 或 1、3、5"
                leadingIcon={<Hash className="h-3.5 w-3.5" />}
                aria-invalid={epErrorHighlight || undefined}
                inputClassName="tabular-nums"
                onValueChange={(selection) => setField("episode_selection", selection)}
              />
            </div>
          </div>
        </div>

        <div className="h-px bg-[var(--border-subtle)]" />

        <div className="space-y-3.5">
          <PathField
            fieldKey="script"
            label="剧本"
            picker="file"
            required
            disabled={locked}
            placeholder="选择或拖入 .docx / .txt 剧本文件"
            leadingIcon={<FileText className="h-3.5 w-3.5" />}
          />

          <PathField
            fieldKey="media_root"
            label="分集素材目录"
            picker="directory"
            required
            disabled={locked}
            placeholder="选择或拖入分集素材根目录（可按「第 N 集」建子目录）"
            leadingIcon={<Film className="h-3.5 w-3.5" />}
          />

          <PathField
            fieldKey="output_root"
            label="输出目录"
            picker="directory"
            required
            disabled={locked}
            placeholder="选择保存工程与工作记录的输出目录（每次自动新建独立任务文件夹）"
            leadingIcon={<FolderOutput className="h-3.5 w-3.5" />}
          />
        </div>
      </StudioGlassCard>

      <StudioGlassCard role="region" aria-label="分析与输出" className="px-5 py-4">
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-[var(--border-divider)] pb-2.5 text-[12px] text-[var(--text-secondary)]">
          <span>音乐 · {librarySource(library, "music", values.music_file).label}</span>
          <span>音效 · {librarySource(library, "sfx", values.sfx_file).label}</span>
          <button className="ml-auto cursor-pointer rounded-full bg-[var(--surface-subtle)] px-2.5 py-1 hover:bg-[var(--surface-hover)]"
            onClick={() => setActiveView("assets")}>素材与模板</button>
          <p className="basis-full leading-relaxed">
            普通短剧按情绪选曲，每集以 2–3 首为主，片长或可用曲目有限时可能更少。只新增烘托剧情或人物心理的设计音效，不加拟音或环境声。
            续跑旧任务时，已保存的配乐和音效不会自动重排。
          </p>
        </div>
        <div className="grid grid-cols-1 gap-3 min-[960px]:grid-cols-[1.15fr_1fr] min-[960px]:items-center min-[960px]:gap-4">
          <AnalysisModeControl disabled={locked} />

          <Switch
            label="仅生成剪辑计划"
            description={values.plan_only
              ? "将仅输出分集计划与核对记录，稍后一键写入达芬奇。"
              : "完成规划后自动写入本机 DaVinci Resolve 并导出工程。"}
            className="border-[var(--border-subtle)] max-[960px]:border-t max-[960px]:pt-3 min-[960px]:border-l min-[960px]:pl-4"
            checked={values.plan_only}
            disabled={locked}
            onCheckedChange={(checked) => setField("plan_only", checked)}
          />
        </div>
      </StudioGlassCard>
    </div>
  );
}
