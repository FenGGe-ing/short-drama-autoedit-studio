import { motion } from "motion/react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  Cpu,
  FolderCog,
  HardDrive,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { BlurSwap, FluidHeight } from "@/components/motion/primitives";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { PathField } from "@/components/ui/path-field";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { SPRING_SNAPPY } from "@/lib/motion";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import { ModelApiSettings } from "./ModelApiSettings";

export function EnvironmentView({ scoreBusy }: { scoreBusy: boolean }) {
  const { values, environment, envPathsExpanded, setEnvPathsExpanded, runtime } = useAppStore();
  const locked = runtime.busy;

  const hasCustomModel = values.model_profile_file.trim().length > 0;
  const apiEnabled = environment.modelApi?.enabled === true;
  const apiInvalid = environment.modelApi?.invalid === true;
  const isExpanded = envPathsExpanded;

  return (
    <div className="mx-auto w-full max-w-[880px] space-y-4 pb-2">
      <div className="space-y-1">
        <h1 className="text-[19px] font-semibold tracking-[-0.02em] text-[var(--text-primary)]">
          环境与高级
        </h1>
        <p className="text-[12.5px] text-[var(--text-secondary)]">
          管理决策模型、API 密钥、DaVinci Resolve 接口和画面修正选项。
        </p>
      </div>

      {/* Card 1: Runtime Environment */}
      <StudioGlassCard role="region" aria-label="运行环境" className="space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5">
            <h2 className="text-[13.5px] font-semibold text-[var(--text-primary)]">运行环境</h2>
            <p className="text-[12px] text-[var(--text-muted)]">
              语音识别使用便携包内的本地组件。读写工程时需要连接本机 DaVinci Resolve。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <BlurSwap swapKey={environment.hasAsrRuntime ? "asr-ok" : "asr-miss"} inline yOffset={3} blurPx={3}>
              <Badge tone={environment.hasAsrRuntime ? "success" : "warning"} dot>
                {environment.hasAsrRuntime ? "本地组件就绪" : "缺少组件目录"}
              </Badge>
            </BlurSwap>
            <BlurSwap
              swapKey={
                environment.hasResolve
                  ? "res-ok"
                  : values.plan_only
                    ? "res-plan"
                    : "res-miss"
              }
              inline
              yOffset={3}
              blurPx={3}
            >
              <Badge
                tone={
                  environment.hasResolve
                    ? "success"
                    : values.plan_only
                      ? "neutral"
                      : "warning"
                }
                dot
              >
                {environment.hasResolve
                  ? "Resolve 已识别"
                  : values.plan_only
                    ? "仅计划模式"
                    : "未识别 Resolve"}
              </Badge>
            </BlurSwap>
          </div>
        </div>

        {/* Resolve Home (Primary visible field) */}
        <PathField
          fieldKey="resolve_home"
          label="Resolve 安装目录"
          picker="directory"
          required={!values.plan_only}
          optionalTag={values.plan_only ? "仅计划模式可留空" : undefined}
          disabled={locked}
          placeholder="需指向包含 fusionscript.dll 的 DaVinci Resolve 安装目录"
          leadingIcon={<HardDrive className="h-3.5 w-3.5" />}
          statusNode={
            environment.hasResolve ? (
              <span className="inline-flex items-center gap-1 text-[11.5px] text-[var(--status-success)]">
                <CheckCircle2 className="h-3 w-3" />
                <span>已检测到脚本接口</span>
              </span>
            ) : !values.plan_only ? (
              <span className="inline-flex items-center gap-1 text-[11.5px] text-[var(--status-warning)]">
                <AlertCircle className="h-3 w-3" />
                <span>未找到 fusionscript.dll</span>
              </span>
            ) : null
          }
        />

        {/* Built-in Model Status Strip */}
        <div className="flex items-center justify-between gap-3 rounded-[18px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-3.5 py-2.5">
          <div className="flex items-center gap-2.5 min-w-0">
            <Sparkles className="h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
            <div className="min-w-0">
              <div className="truncate text-[12.5px] font-medium text-[var(--text-primary)]">
                本地决策模型 · {hasCustomModel ? "自定义实验模型" : environment.bundledModelLabel || "内置 Qwen4"}
              </div>
              <p className="text-[11.5px] text-[var(--text-muted)]">
                {apiInvalid ? "本地配置已保留，请先处理下方 API 设置。" : apiEnabled ? "已保留本地配置，切回本地后使用。" : hasCustomModel
                  ? "正在使用实验模型配置，清空配置路径可恢复内置 Qwen4。" : "默认使用内置 Qwen4，可在下方指定实验模型。"}
              </p>
            </div>
          </div>
          <Badge className={cn("shrink-0", !apiEnabled && !apiInvalid && "text-[#065f46] dark:text-[var(--status-success)]")}
            tone={apiEnabled || apiInvalid ? "neutral" : "success"} dot>
            {apiInvalid ? "已保留" : apiEnabled ? "未启用" : hasCustomModel || environment.hasBundledModel ? "当前使用" : "自动探测"}
          </Badge>
        </div>

        <ModelApiSettings locked={locked || scoreBusy} />

        <div
          className={cn(
            "rounded-[22px] border border-transparent transition-colors duration-250",
            isExpanded && "border-[var(--border-subtle)] bg-[var(--surface-subtle)]"
          )}
        >
          <Button
            variant="subtle"
            aria-expanded={isExpanded}
            aria-controls="advanced-runtime-paths"
            onClick={() => setEnvPathsExpanded((prev) => !prev)}
            className="h-auto! w-full min-w-0 justify-between! gap-3 px-4! py-2.5! text-left"
          >
            <div className="min-w-0">
              <div className="text-[12.5px] font-medium text-[var(--text-primary)]">
                本地组件目录与实验模型配置
              </div>
              <div className="mt-0.5 truncate font-mono-code text-[11.5px] text-[var(--text-muted)]">
                {values.installation || "默认自动识别当前便携目录"}
              </div>
            </div>
            <motion.span
              aria-hidden="true"
              animate={{ rotate: isExpanded ? 180 : 0 }}
              transition={SPRING_SNAPPY}
              className="flex size-6 shrink-0 items-center justify-center rounded-full text-[var(--text-muted)]"
            >
              <ChevronDown className="h-4 w-4" />
            </motion.span>
          </Button>

          <FluidHeight open={isExpanded}>
            <div id="advanced-runtime-paths" className="space-y-3.5 px-3.5 py-3.5">
              <PathField
                fieldKey="installation"
                label="本地组件目录"
                picker="directory"
                required
                disabled={locked}
                placeholder="指向包含 runtime 与 autoedit 离线组件的目录"
                description="默认会自动识别当前便携目录；仅在手动迁移组件位置时需要调整。"
                leadingIcon={<FolderCog className="h-3.5 w-3.5" />}
              />

              <PathField
                fieldKey="model_profile_file"
                label="实验模型配置"
                picker="file"
                disabled={locked}
                optionalTag={apiEnabled ? "仅本地模式生效" : "留空使用内置 Qwen4"}
                placeholder="选择或拖入自定义模型 .json 配置文件"
                description={apiEnabled ? "API 已启用，当前任务不会使用此配置。" : "使用默认内置 Qwen4 模型时，请保持此处留空。"}
                leadingIcon={<Cpu className="h-3.5 w-3.5" />}
              />
            </div>
          </FluidHeight>
        </div>
      </StudioGlassCard>

      {/* Card 2: Advanced Options */}
      <StudioGlassCard role="region" aria-label="高级选项" className="space-y-3.5 p-5">
        <div className="flex items-baseline justify-between gap-2">
          <h2 className="text-[13.5px] font-semibold text-[var(--text-primary)]">高级选项</h2>
          <span className="text-[12px] text-[var(--text-muted)]">
            按集应用画面修正，同时保留原对白与字幕时码
          </span>
        </div>

        <PathField
          fieldKey="picture_fixes_file"
          label="画面修正清单"
          picker="file"
          disabled={locked}
          optionalTag="选填 · JSON"
          showClear
          placeholder="选择或拖入画面修正 .json 清单（点击右侧 × 可一键清空）"
          leadingIcon={<SlidersHorizontal className="h-3.5 w-3.5" />}
        />
      </StudioGlassCard>
    </div>
  );
}
