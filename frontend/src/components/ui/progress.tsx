import { motion } from "motion/react";
import { SPRING_GENTLE } from "@/lib/motion";
import { cn } from "@/lib/utils";

interface ProgressBarProps {
  value: number;
  active?: boolean;
  tone?: "default" | "success" | "warning" | "danger";
  size?: "sm" | "md";
  className?: string;
}

export function ProgressBar({
  value,
  active = false,
  tone = "default",
  size = "md",
  className,
}: ProgressBarProps) {
  const clamped = Math.max(0, Math.min(100, Number.isFinite(value) ? value : 0));

  const fillClass = {
    default: "bg-[var(--action-primary-bg)]",
    success: "bg-[var(--status-success)]",
    warning: "bg-[var(--status-warning)]",
    danger: "bg-[var(--status-danger)]",
  }[tone];

  return (
    <div
      className={cn(
        "relative w-full overflow-hidden rounded-full bg-[var(--surface-hover)]",
        size === "sm" ? "h-1.5" : "h-2",
        className
      )}
      role="progressbar"
      aria-valuenow={Math.round(clamped)}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <motion.div
        initial={false}
        animate={{ width: `${clamped}%` }}
        transition={SPRING_GENTLE}
        className={cn(
          "relative h-full rounded-full transition-colors duration-300",
          fillClass,
          active && clamped > 0 && clamped < 100 && "progress-shimmer"
        )}
      />
    </div>
  );
}
