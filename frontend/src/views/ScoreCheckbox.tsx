import type { ComponentPropsWithoutRef, ReactNode } from "react";
import { Check } from "lucide-react";
import { cn } from "@/lib/utils";

type ScoreCheckboxProps = Omit<ComponentPropsWithoutRef<"input">, "type" | "className" | "children"> & {
  children: ReactNode;
  className?: string;
};

export function ScoreCheckbox({ children, className, title, checked, disabled, ...inputProps }: ScoreCheckboxProps) {
  return (
    <label title={title} className={cn("relative flex min-w-0 items-start gap-2 text-[13px] leading-5", className)}>
      {/* A full-row hit area preserves the pointer modifiers and keeps native keyboard behavior. */}
      <input {...inputProps} type="checkbox" checked={checked} disabled={disabled}
        className="peer absolute inset-0 z-10 m-0 h-full w-full cursor-pointer opacity-0 disabled:cursor-not-allowed" />
      <span aria-hidden="true" className="mt-0.5 flex size-[18px] shrink-0 items-center justify-center rounded-[5px] border border-[var(--border-strong)] bg-[image:var(--glass-control-fill)] shadow-[var(--inner-highlight)] peer-checked:border-[var(--status-running)] peer-checked:bg-[var(--status-running)] peer-checked:bg-none peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-[var(--status-running)]">
        {checked && <Check className="size-3.5 text-white dark:text-[#0f172a]" strokeWidth={2.75} />}
      </span>
      {children}
    </label>
  );
}
