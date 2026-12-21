import { BlurSwap } from "@/components/motion/primitives";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { canUseUltra } from "@/lib/modelApi";
import type { AnalysisMode } from "@/lib/types";
import { useAppStore } from "@/store/appStore";

const modes: { value: AnalysisMode; label: string; description: string }[] = [
  { value: "balanced", label: "均衡", description: "动态抽取 8～12 帧，兼顾速度与细节。" },
  { value: "thorough", label: "精细", description: "动态抽取 12～16 帧，细查动作与情绪变化。" },
  { value: "ultra", label: "超精细", description: "按剧情加帧并加强复核，API 用量可能增加。" },
];

export function AnalysisModeControl({ disabled, score = false }: { disabled: boolean; score?: boolean }) {
  const { values, setField, environment } = useAppStore();
  const mode = values.analysis_mode;
  const external = canUseUltra(environment.modelApi);
  const options = external ? modes : modes.filter(({ value }) => value !== "ultra");
  const selected = options.find(({ value }) => value === mode);

  return (
    <div className="flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-2">
      <div className={score ? "min-w-0 space-y-1" : "min-w-0 flex-[1_1_8rem] space-y-1"}>
        <div className="text-[13px] font-semibold text-[var(--text-primary)]">分析模式</div>
        <BlurSwap swapKey={mode} yOffset={3} blurPx={3}>
          <p className="text-[12px] leading-snug text-[var(--text-secondary)]">
            {!selected ? "超精细需要启用 API，请先切换模式。"
              : score ? "与新建剪辑共用此设置。" : selected.description}
          </p>
        </BlurSwap>
      </div>
      <SegmentedControl
        label="分析模式" size="sm" options={options} value={mode} disabled={disabled}
        className="[&_[aria-checked=false]]:text-[var(--text-secondary)]"
        onChange={(next) => { if (next !== "ultra" || external) setField("analysis_mode", next); }}
      />
    </div>
  );
}
