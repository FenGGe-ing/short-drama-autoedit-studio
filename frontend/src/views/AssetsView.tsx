import { Clapperboard, Info, Music2, Sparkles, Subtitles } from "lucide-react";
import { PathField } from "@/components/ui/path-field";
import { StudioGlassCard } from "@/components/ui/studio-glass-card";
import { librarySource, librarySourceHint } from "@/lib/virtualLibrary";
import { useAppStore } from "@/store/appStore";
import type { VirtualLibrary } from "@/store/virtualLibrary";
import { VirtualLibraryPanel } from "./VirtualLibraryPanel";

function SourceStatus({ label, note }: ReturnType<typeof librarySource>) {
  return <span className="text-[12px] text-[var(--text-secondary)]">{label}{note && ` · ${note}`}</span>;
}

export function AssetsView({ library }: { library: VirtualLibrary }) {
  const { runtime, values } = useAppStore();
  const locked = runtime.busy;
  const source = library.sourceState;

  return (
    <div className="mx-auto w-full max-w-[880px] space-y-3.5 pb-1">
      <div className="space-y-0.5">
        <h1 className="text-[19px] font-semibold tracking-[-0.02em] text-[var(--text-primary)]">
          素材与模板
        </h1>
        <p className="text-[12.5px] text-[var(--text-secondary)]">
          自定义字幕样式、片尾画面以及配乐音效素材来源。
        </p>
      </div>

      <VirtualLibraryPanel library={library} />

      {/* Templates */}
      <StudioGlassCard role="region" aria-label="字幕与尾帧模板" className="space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-[13.5px] font-semibold text-[var(--text-primary)]">字幕与尾帧模板</h2>
          <span className="text-[12px] text-[var(--text-muted)]">
            留空自动使用内置竖屏字幕样式与尾帧
          </span>
        </div>

        <div className="space-y-3">
          <PathField
            fieldKey="subtitle_template"
            label="字幕模板"
            picker="file"
            disabled={locked}
            optionalTag="留空使用内置样式"
            placeholder="选择或拖入 .drt / .preset 字幕模板"
            leadingIcon={<Subtitles className="h-3.5 w-3.5" />}
          />

          <PathField
            fieldKey="tail_template"
            label="尾帧模板"
            picker="file"
            disabled={locked}
            optionalTag="留空使用内置尾帧"
            placeholder="选择或拖入 .mov 片尾视频文件"
            leadingIcon={<Clapperboard className="h-3.5 w-3.5" />}
          />
        </div>
      </StudioGlassCard>

      {/* Keep manual paths editable as per-role fallbacks. */}
      <StudioGlassCard role="region" aria-label="音乐与音效库" className="space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-[13.5px] font-semibold text-[var(--text-primary)]">手动指定音乐与音效</h2>
          <span className="text-[12px] text-[var(--text-muted)]">
            支持单首音频、素材目录或 Markdown 索引
          </span>
        </div>

        <div className="space-y-3">
          <PathField
            fieldKey="music_file"
            label="音乐"
            picker="either"
            disabled={locked}
            optionalTag="音频 / 目录 / .md"
            statusNode={<SourceStatus {...librarySource(source, "music", values.music_file)} />}
            placeholder="选择或拖入音乐文件、目录或索引"
            leadingIcon={<Music2 className="h-3.5 w-3.5" />}
          />

          <PathField
            fieldKey="sfx_file"
            label="音效"
            picker="either"
            disabled={locked}
            optionalTag="音频 / 目录 / .md"
            statusNode={<SourceStatus {...librarySource(source, "sfx", values.sfx_file)} />}
            placeholder="选择或拖入音效文件、目录或索引"
            leadingIcon={<Sparkles className="h-3.5 w-3.5" />}
          />
        </div>

        <div className="flex items-start gap-2 rounded-[16px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-3 py-2 text-[12px] leading-relaxed text-[var(--text-secondary)]">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
          <p className="min-w-0 flex-1">
            {librarySourceHint(source)}
            <br />
            总库索引（<span className="font-mono-code">README.md</span> /{" "}
            <span className="font-mono-code">AGENTS.md</span> /{" "}
            <span className="font-mono-code">catalog_summary.md</span>
            ）可同时填入两栏，程序按栏位自动区分音乐与音效。
          </p>
        </div>
      </StudioGlassCard>
    </div>
  );
}
