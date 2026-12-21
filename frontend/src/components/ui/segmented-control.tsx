import type { KeyboardEvent } from "react";
import { Field } from "@ui-sdk/react/field";
import { GlassTabs } from "@/components/liquid-glass/glass-tabs";
import { cn } from "@/lib/utils";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  badge?: string | number;
}

interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  label: string;
  disabled?: boolean;
  className?: string;
  size?: "sm" | "md";
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  label,
  disabled = false,
  className,
  size = "md",
}: SegmentedControlProps<T>) {
  const selectBoundary = (event: KeyboardEvent<HTMLDivElement>) => {
    if (disabled || event.defaultPrevented || (event.key !== "Home" && event.key !== "End")) return;
    const radios = event.currentTarget.querySelectorAll<HTMLButtonElement>('button[role="radio"]');
    const target = radios[event.key === "Home" ? 0 : radios.length - 1];
    if (!target || target.getAttribute("aria-disabled") === "true") return;
    event.preventDefault();
    target.focus();
    if (target.getAttribute("aria-checked") !== "true") target.click();
  };

  return (
    <Field disabled={disabled} onKeyDown={selectBoundary} className="inline-flex shrink-0">
      <GlassTabs<T>
        aria-label={label}
        options={options.map((option) => ({
          value: option.value,
          label: option.badge === undefined ? option.label : (
            <span className="inline-flex items-center gap-1.5">
              {option.label}
              <span className="rounded-full bg-black/10 px-1.5 py-0.5 text-[11px] leading-none tabular-nums dark:bg-white/10">
                {option.badge}
              </span>
            </span>
          ),
        }))}
        value={value}
        onValueChange={(next) => { if (!disabled) onChange(next); }}
        size={size}
        highlightClassName="bg-[#f9fafb] dark:bg-[#253147]"
        className={cn(
          "border border-[var(--border-subtle)]",
          disabled && "opacity-55 [&_[role=radio]]:pointer-events-none",
          className
        )}
      />
    </Field>
  );
}
