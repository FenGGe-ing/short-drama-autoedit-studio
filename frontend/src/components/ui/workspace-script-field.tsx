import { useLayoutEffect, useRef, useState } from "react";
import { FileText } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cleanScriptPath, SCRIPT_FORMAT_ERROR, SCRIPT_PATH_EVENT, validScriptPath, type ScriptField } from "@/lib/workspaceScript";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import type { ScriptBinding } from "@/store/workspaceScript";

export function WorkspaceScriptField({ id, binding, locked }: { id: ScriptField; binding: ScriptBinding; locked: boolean }) {
  const { activeDropField, setActiveDropField } = useAppStore();
  const input = useRef<HTMLInputElement>(null);
  const [pasteError, setPasteError] = useState("");
  const disabled = locked || binding.disabled;
  const score = id === "score-script";
  const label = score ? "多集剧本" : "剧本";
  const { setPath, path, pending, error, retry } = binding;
  useLayoutEffect(() => {
    const field = input.current;
    if (!field || disabled) return;
    const handleDrop = (event: Event) => {
      setPasteError("");
      void setPath((event as CustomEvent<string>).detail);
    };
    field.addEventListener(SCRIPT_PATH_EVENT, handleDrop);
    return () => field.removeEventListener(SCRIPT_PATH_EVENT, handleDrop);
  }, [disabled, setPath]);

  return (
    <div className="min-w-0 space-y-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor={id} className="text-[13px] font-medium">{label}</label>
        <Badge className="px-2 text-[11px]">选填 · 按工程记忆</Badge>
      </div>
      <div data-drop-field={id} className={cn("flex min-w-0 items-center gap-2 rounded-full",
        !disabled && activeDropField === id && "outline-2 outline-offset-2 outline-[var(--border-focus)]")}
        onDragOver={event => {
          if (!disabled) { event.preventDefault(); setActiveDropField(id); }
        }}
        onDragLeave={event => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setActiveDropField(null);
        }}>
        <Input id={id} ref={input} value={path} title={path} data-script-revision={binding.revision.current}
          disabled={disabled} className="min-w-0 flex-1"
          autoComplete="off" spellCheck={false} aria-describedby={id + "-hint"} aria-invalid={!!error}
          clearable clearLabel={"清空" + label} leadingIcon={<FileText />}
          placeholder="选择、粘贴或拖入 .docx / .txt 剧本" inputClassName="text-[13px]! text-ellipsis focus:text-clip"
          onValueChange={value => { setPasteError(""); void setPath(value); }}
          onKeyDown={event => { if (event.key === "Enter" && path && !pending) void retry(); }}
          onPaste={event => {
            event.preventDefault();
            const value = cleanScriptPath(event.clipboardData.getData("text/plain"));
            if (!validScriptPath(value)) return setPasteError(SCRIPT_FORMAT_ERROR);
            setPasteError("");
            void setPath(value);
          }} />
        {!score && path && !error && (
          <Button size="sm" disabled={disabled || pending} onClick={retry}>读取</Button>
        )}
        <Button size="sm" disabled={disabled} onClick={() => { setPasteError(""); void binding.pick(); }} aria-label={"选择" + label}>
          <FileText aria-hidden />选择
        </Button>
      </div>
      <div id={id + "-hint"} className="text-[12px] leading-relaxed text-[var(--text-secondary)] [overflow-wrap:anywhere]">
        {error || pasteError ? (
          <div role="alert" className="flex flex-wrap items-center gap-2">
            <span className="text-[#991b1b] dark:text-[var(--status-danger)]">{error || pasteError}</span>
            {error && <Button variant="subtle" size="xs" disabled={disabled} onClick={retry}>重试</Button>}
            {error && !path && <Button variant="subtle" size="xs" disabled={disabled} onClick={() => setPath("")}>清除记录</Button>}
          </div>
        ) : pending ? <span role="status">正在核对剧本…</span>
          : score ? "仅用于当前工程配乐。自动核对集号和对白，留空或无法匹配时只参考本集成片。"
            : "仅记住当前工程的剧本路径。读取后自动匹配分集，留空时自动听写。"}
      </div>
    </div>
  );
}
