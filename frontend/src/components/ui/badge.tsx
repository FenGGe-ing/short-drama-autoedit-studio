import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[12px] font-medium leading-tight tracking-[-0.005em] select-none",
  {
    variants: {
      tone: {
        neutral: "border-[var(--border-subtle)] bg-[var(--surface-subtle)] text-[var(--text-secondary)]",
        running:
          "border-[var(--status-running-border)] bg-[var(--status-running-bg)] text-[var(--status-running)]",
        success:
          "border-[var(--status-success-border)] bg-[var(--status-success-bg)] text-[var(--status-success)]",
        warning:
          "border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] text-[var(--status-warning)]",
        danger:
          "border-[var(--status-danger-border)] bg-[var(--status-danger-bg)] text-[var(--status-danger)]",
      },
    },
    defaultVariants: {
      tone: "neutral",
    },
  }
);

export type BadgeTone = NonNullable<VariantProps<typeof badgeVariants>["tone"]>;

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  dot?: boolean;
  pulse?: boolean;
}

export function Badge({ className, tone = "neutral", dot = false, pulse = false, children, ...props }: BadgeProps) {
  return (
    <span className={cn(badgeVariants({ tone }), className)} {...props}>
      {dot && (
        <span className="relative flex h-1.5 w-1.5 shrink-0">
          {pulse && (
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-current opacity-65" />
          )}
          <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-current" />
        </span>
      )}
      {children}
    </span>
  );
}

export function stateToBadgeTone(state: string, cancelRequested = false): BadgeTone {
  if (cancelRequested && !["completed", "partial", "failed", "cancelled"].includes(state)) {
    return "warning";
  }
  switch (state) {
    case "completed":
      return "success";
    case "running":
    case "starting":
      return "running";
    case "partial":
    case "cancelled":
    case "ready":
      return "warning";
    case "failed":
      return "danger";
    default:
      return "neutral";
  }
}
