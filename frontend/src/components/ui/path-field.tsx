import * as React from "react";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { FileText, FolderOpen, Upload } from "lucide-react";
import { GlassButtonGroup, GlassButtonGroupItem } from "@/components/liquid-glass/glass-button-group";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import type { PathFieldKey, PickerMode } from "@/lib/types";
import "./path-field.css";

const pathPickerChoices = [
  { mode: "file", word: "文件", Icon: FileText },
  { mode: "directory", word: "目录", Icon: FolderOpen },
] as const;

interface PathFieldProps {
  fieldKey: PathFieldKey;
  label: string;
  picker: PickerMode;
  placeholder?: string;
  description?: string;
  required?: boolean;
  optionalTag?: string;
  leadingIcon?: React.ReactNode;
  disabled?: boolean;
  showClear?: boolean;
  statusNode?: React.ReactNode;
}

export function PathField({
  fieldKey,
  label,
  picker,
  placeholder,
  description,
  required = false,
  optionalTag,
  leadingIcon,
  disabled = false,
  showClear = true,
  statusNode,
}: PathFieldProps) {
  const {
    values,
    setField,
    pickPath,
    validationSignal,
    isDraggingGlobal,
    activeDropField,
    setActiveDropField,
  } = useAppStore();

  const value = values[fieldKey];
  const isDropActive = activeDropField === fieldKey;

  const inputRef = useRef<HTMLInputElement | null>(null);
  const prevValueRef = useRef(value);
  const [washNonce, setWashNonce] = useState(0);
  const [errorHighlight, setErrorHighlight] = useState(false);
  const [pointedPicker, setPointedPicker] = useState<Exclude<PickerMode, "either">>();

  // Trigger a soft confirmation shimmer wash when a full path is dropped or picked
  useEffect(() => {
    const prev = prevValueRef.current;
    prevValueRef.current = value;
    if (value && value !== prev && Math.abs(value.length - prev.length) >= 4) {
      setWashNonce((n) => n + 1);
    }
  }, [value]);

  // Trigger tactile spring shake + soft rose glow when start_job validation targets this field
  const isValidationTarget =
    validationSignal.field === fieldKey && validationSignal.nonce > 0;
  useEffect(() => {
    if (!isValidationTarget) return;
    setErrorHighlight(true);
    inputRef.current?.focus();
    inputRef.current?.dispatchEvent(new Event("invalid"));
    const timer = window.setTimeout(() => setErrorHighlight(false), 1200);
    return () => window.clearTimeout(timer);
  }, [isValidationTarget, validationSignal.nonce]);

  const handleDragEnter = (event: React.DragEvent) => {
    if (disabled) return;
    event.preventDefault();
    setActiveDropField(fieldKey);
  };

  const handleDragOver = (event: React.DragEvent) => {
    if (disabled) return;
    event.preventDefault();
    if (activeDropField !== fieldKey) {
      setActiveDropField(fieldKey);
    }
  };

  const handleDragLeave = (event: React.DragEvent) => {
    if (disabled) return;
    const related = event.relatedTarget as Node | null;
    if (!event.currentTarget.contains(related)) {
      if (activeDropField === fieldKey) {
        setActiveDropField(null);
      }
    }
  };

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <label
            htmlFor={`field-${fieldKey}`}
            className="text-[13px] font-medium text-[var(--text-primary)] tracking-[-0.005em]"
          >
            {label}
          </label>
          {required && (
            <span className="text-[11px] font-medium text-[var(--text-muted)]">必填</span>
          )}
          {optionalTag && (
            <span className="rounded-full bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11px] text-[var(--text-muted)]">
              {optionalTag}
            </span>
          )}
        </div>
        {statusNode}
      </div>

      <div
        data-drop-field={fieldKey}
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2"
      >
        <div
          className={cn(
            "relative min-w-[min(100%,10rem)] flex-1 basis-40 rounded-full",
            errorHighlight && "outline-2 outline-offset-2 outline-[var(--status-danger-border)]",
            isDraggingGlobal && !isDropActive && !disabled && "outline-1 outline-dashed outline-[var(--border-strong)]",
            isDropActive && !disabled && "outline-2 outline-offset-2 outline-[var(--border-focus)]"
          )}
        >
          <Input
            ref={inputRef}
            id={`field-${fieldKey}`}
            type="text"
            value={value}
            title={value || placeholder}
            placeholder={placeholder}
            disabled={disabled}
            spellCheck={false}
            aria-invalid={errorHighlight || undefined}
            onValueChange={(path) => setField(fieldKey, path)}
            leadingIcon={leadingIcon}
            clearable={showClear}
            clearLabel={`清空${label}`}
            inputClassName={cn(
              "text-ellipsis focus:text-clip",
              value && "font-mono-code text-[12.5px]"
            )}
          />

          {washNonce > 0 && (
            <span
              key={washNonce}
              aria-hidden="true"
              className="animate-confirm-wash pointer-events-none absolute inset-0 z-10 rounded-full bg-[var(--confirm-wash)]"
            />
          )}

          <AnimatePresence>
            {isDropActive && !disabled && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
                className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center gap-2 rounded-full border border-[var(--border-focus)] bg-[var(--surface-solid)] px-3"
              >
                <Upload className="h-3.5 w-3.5 shrink-0 text-[var(--text-primary)]" />
                <span className="truncate text-[12.5px] font-medium text-[var(--text-primary)]">
                  松开以填入{label}
                </span>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {picker === "either" ? (
          <GlassButtonGroup aria-label={`选择${label}`} className="path-picker-pair" data-pointed-picker={pointedPicker}>
            {pathPickerChoices.map(({ mode, word, Icon }) => {
              const name = `浏览${label}（${word}）`;
              return (
                <GlassButtonGroup key={mode} size="md" material="clear">
                  <GlassButtonGroupItem
                    reveal={word}
                    aria-label={name}
                    title={name}
                    data-picker-choice={mode}
                    disabled={disabled}
                    onPointerEnter={() => setPointedPicker(mode)}
                    onPointerLeave={(event) => {
                      if (event.pointerType !== "touch") {
                        setPointedPicker((current) => current === mode ? undefined : current);
                      }
                    }}
                    onFocus={(event) => {
                      if (event.currentTarget.matches(":focus-visible")) setPointedPicker(undefined);
                    }}
                    onClick={() => pickPath(fieldKey, mode)}
                  >
                    <Icon aria-hidden="true" />
                  </GlassButtonGroupItem>
                </GlassButtonGroup>
              );
            })}
          </GlassButtonGroup>
        ) : (
          <GlassButtonGroup aria-label={`路径选择·${label}`} size="md" material="clear">
            <GlassButtonGroupItem
              reveal="浏览"
              disabled={disabled}
              aria-label={`浏览${label}`}
              title={`浏览${label}`}
              onClick={() => pickPath(fieldKey, picker)}
            >
              {picker === "file" ? <FileText aria-hidden="true" /> : <FolderOpen aria-hidden="true" />}
            </GlassButtonGroupItem>
          </GlassButtonGroup>
        )}
      </div>

      {description && (
        <p className="text-[12px] leading-relaxed text-[var(--text-muted)]">{description}</p>
      )}
    </div>
  );
}
