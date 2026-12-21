import * as React from "react";
import { GlassButtonGroupItem } from "@/components/liquid-glass/glass-button-group";
import { Button } from "@/components/ui/button";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Check, Copy } from "lucide-react";
import { SPRING_GENTLE, SPRING_SMOOTH, SPRING_SNAPPY } from "@/lib/motion";
import { cn } from "@/lib/utils";

/* ============================================================================
 * 1. BlurSwap — Yanis Lebzar signature optical blur-dissolve state swap
 * ========================================================================== */
interface BlurSwapProps {
  swapKey: string | number;
  children: React.ReactNode;
  className?: string;
  yOffset?: number;
  blurPx?: number;
  inline?: boolean;
}

export function BlurSwap({
  swapKey,
  children,
  className,
  yOffset = 4,
  blurPx = 4,
  inline = false,
}: BlurSwapProps) {
  const Wrapper = inline ? motion.span : motion.div;
  return (
    <AnimatePresence mode="popLayout" initial={false}>
      <Wrapper
        key={swapKey}
        initial={{ opacity: 0, y: yOffset, filter: `blur(${blurPx}px)` }}
        animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
        exit={{ opacity: 0, y: -yOffset, filter: `blur(${blurPx}px)` }}
        transition={SPRING_SNAPPY}
        className={cn(inline ? "inline-flex items-center" : "block", className)}
      >
        {children}
      </Wrapper>
    </AnimatePresence>
  );
}

/* ============================================================================
 * 2. RollingNumber — Slot-machine / odometer per-digit spring roller
 * ========================================================================== */
interface RollingNumberProps {
  value: number;
  format?: (n: number) => string;
  className?: string;
}

export function RollingNumber({
  value,
  format = (n) => String(Math.round(n)),
  className,
}: RollingNumberProps) {
  const prevRef = useRef(value);
  const direction = value >= prevRef.current ? 1 : -1;
  useEffect(() => {
    prevRef.current = value;
  }, [value]);

  const formatted = format(value);
  const chars = Array.from(formatted);

  return (
    <span className={cn("inline-flex items-baseline tabular-nums", className)}>
      {chars.map((char, idx) => {
        const isDigit = char >= "0" && char <= "9";
        // Anchor keys from the right so 9 -> 10 keeps the ones-column slot aligned
        const slotKey = `pos-${chars.length - 1 - idx}`;
        if (!isDigit) {
          return (
            <span key={`${slotKey}-sep`} className="inline-block">
              {char}
            </span>
          );
        }
        return (
          <span
            key={slotKey}
            className="relative inline-flex h-[1.15em] overflow-hidden align-baseline"
          >
            <AnimatePresence mode="popLayout" initial={false}>
              <motion.span
                key={char}
                initial={{
                  y: direction > 0 ? "68%" : "-68%",
                  opacity: 0,
                  filter: "blur(3px)",
                }}
                animate={{ y: "0%", opacity: 1, filter: "blur(0px)" }}
                exit={{
                  y: direction > 0 ? "-68%" : "68%",
                  opacity: 0,
                  filter: "blur(3px)",
                }}
                transition={SPRING_SNAPPY}
                className="inline-block leading-[1.15]"
              >
                {char}
              </motion.span>
            </AnimatePresence>
          </span>
        );
      })}
    </span>
  );
}

/* ============================================================================
 * 3. FluidHeight — ResizeObserver-driven spring height container (accordions)
 * ========================================================================== */
interface FluidHeightProps {
  open: boolean;
  children: React.ReactNode;
  className?: string;
}

export function FluidHeight({ open, children, className }: FluidHeightProps) {
  const innerRef = useRef<HTMLDivElement | null>(null);
  const [measured, setMeasured] = useState<number>(0);

  useEffect(() => {
    const el = innerRef.current;
    if (!el) return;
    const update = () => setMeasured(el.scrollHeight);
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [open, children]);

  return (
    <motion.div
      initial={false}
      animate={{
        height: open ? measured || "auto" : 0,
        opacity: open ? 1 : 0,
      }}
      transition={SPRING_GENTLE}
      style={{ overflow: "hidden" }}
      aria-hidden={!open}
      className={className}
    >
      <motion.div
        ref={innerRef}
        initial={false}
        animate={{
          filter: open ? "blur(0px)" : "blur(4px)",
          y: open ? 0 : -6,
        }}
        transition={SPRING_SMOOTH}
      >
        {children}
      </motion.div>
    </motion.div>
  );
}

/* ============================================================================
 * 4. CopyMorphButton — In-place icon/label morph (Copy -> Check "已复制")
 * ========================================================================== */
interface CopyMorphButtonProps {
  onCopy: () => Promise<boolean>;
  label?: string;
  copiedLabel?: string;
  size?: "xs" | "pill";
  className?: string;
  title?: string;
  children?: React.ReactNode;
  grouped?: boolean;
}

export function CopyMorphButton({
  onCopy,
  label = "复制",
  copiedLabel = "已复制",
  size = "xs",
  className,
  title,
  children,
  grouped = false,
}: CopyMorphButtonProps) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleClick = async () => {
    const ok = await onCopy();
    if (!ok) return;
    setCopied(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopied(false);
      timerRef.current = null;
    }, 1800);
  };

  const icon = copied
    ? <Check aria-hidden="true" className="text-[var(--status-success)]" strokeWidth={2.35} />
    : <Copy aria-hidden="true" />;
  const content = size === "pill"
    ? <>{children}{icon}</>
    : <>{icon}{copied ? copiedLabel : label}</>;

  if (grouped) {
    return (
      <GlassButtonGroupItem title={title} onClick={handleClick} className={className}>
        {content}
      </GlassButtonGroupItem>
    );
  }

  return (
    <Button
      variant="subtle"
      size="xs"
      title={title}
      onClick={handleClick}
      className={cn(size === "pill" && "h-7! px-2.5! text-[11.5px]!", className)}
    >
      {content}
    </Button>
  );
}

/* ============================================================================
 * 5. SegmentedProgressRing — Inspired by Yanis's 00:00 / 00:37 onboarding ring
 *    Shows segmented episode arcs during work and morphs into a drawn check on complete
 * ========================================================================== */
interface SegmentedProgressRingProps {
  progress: number;
  episodeStates?: string[];
  state: string;
  cancelRequested?: boolean;
  size?: number;
}

export function SegmentedProgressRing({
  progress,
  episodeStates = [],
  state,
  cancelRequested = false,
  size = 44,
}: SegmentedProgressRingProps) {
  const isCompleted = state === "completed" && !cancelRequested;
  const isFailed = state === "failed";
  const isWarning = cancelRequested || state === "partial" || state === "cancelled";

  const strokeWidth = 3.2;
  const radius = (size - strokeWidth * 2) / 2;
  const center = size / 2;
  const circumference = 2 * Math.PI * radius;

  // Use discrete episode segments for 2..12 episodes, continuous ring otherwise
  const segmentCount = episodeStates.length >= 2 && episodeStates.length <= 12 ? episodeStates.length : 1;
  const gapPx = segmentCount > 1 ? 4.2 : 0;
  const segmentArc = Math.max(4, (circumference - gapPx * segmentCount) / segmentCount);

  const toneColor = isCompleted
    ? "var(--status-success)"
    : isFailed
      ? "var(--status-danger)"
      : isWarning
        ? "var(--status-warning)"
        : "var(--action-primary-bg)";

  return (
    <div
      className="relative flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      <AnimatePresence mode="popLayout" initial={false}>
        {isCompleted ? (
          <motion.div
            key="completed-badge"
            initial={{ scale: 0.72, opacity: 0, filter: "blur(4px)" }}
            animate={{ scale: 1, opacity: 1, filter: "blur(0px)" }}
            exit={{ scale: 0.8, opacity: 0, filter: "blur(4px)" }}
            transition={SPRING_SMOOTH}
            className="flex h-full w-full items-center justify-center rounded-full border border-[var(--status-success-border)] bg-[var(--status-success-bg)] shadow-[var(--shadow-pill)]"
          >
            <svg width={size * 0.5} height={size * 0.5} viewBox="0 0 20 20" fill="none">
              <motion.path
                d="M4.2 10.4L8.2 14.3L16 6.2"
                stroke="var(--status-success)"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
                initial={{ pathLength: 0, opacity: 0.4 }}
                animate={{ pathLength: 1, opacity: 1 }}
                transition={{ type: "spring", visualDuration: 0.42, bounce: 0.14 }}
              />
            </svg>
          </motion.div>
        ) : (
          <motion.svg
            key="ring"
            width={size}
            height={size}
            viewBox={`0 0 ${size} ${size}`}
            className="-rotate-90"
            initial={{ scale: 0.88, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            exit={{ scale: 0.84, opacity: 0, filter: "blur(3px)" }}
            transition={SPRING_SMOOTH}
          >
            {segmentCount === 1 ? (
              <>
                <circle
                  cx={center}
                  cy={center}
                  r={radius}
                  fill="none"
                  stroke="var(--surface-hover)"
                  strokeWidth={strokeWidth}
                />
                <motion.circle
                  cx={center}
                  cy={center}
                  r={radius}
                  fill="none"
                  stroke={toneColor}
                  strokeWidth={strokeWidth}
                  strokeLinecap="round"
                  strokeDasharray={circumference}
                  initial={false}
                  animate={{
                    strokeDashoffset: circumference * (1 - Math.max(0, Math.min(100, progress)) / 100),
                  }}
                  transition={SPRING_GENTLE}
                />
              </>
            ) : (
              episodeStates.slice(0, segmentCount).map((epState, idx) => {
                const startOffset = idx * (segmentArc + gapPx);
                const done = epState === "completed" || epState === "skipped" || epState === "ready";
                const running = epState === "running" || epState === "starting";
                const failed = epState === "failed";
                const segColor = done
                  ? "var(--status-success)"
                  : failed
                    ? "var(--status-danger)"
                    : running
                      ? "var(--status-running)"
                      : "var(--surface-hover)";
                return (
                  <g key={`seg-${idx}`}>
                    <circle
                      cx={center}
                      cy={center}
                      r={radius}
                      fill="none"
                      stroke="var(--surface-hover)"
                      strokeWidth={strokeWidth}
                      strokeLinecap="round"
                      strokeDasharray={`${segmentArc} ${circumference - segmentArc}`}
                      strokeDashoffset={-startOffset}
                    />
                    <motion.circle
                      cx={center}
                      cy={center}
                      r={radius}
                      fill="none"
                      stroke={segColor}
                      strokeWidth={strokeWidth}
                      strokeLinecap="round"
                      initial={false}
                      animate={{
                        strokeDasharray: `${done ? segmentArc : running ? segmentArc * 0.55 : failed ? segmentArc : 0.001} ${circumference}`,
                        opacity: done || running || failed ? 1 : 0,
                      }}
                      strokeDashoffset={-startOffset}
                      transition={SPRING_SMOOTH}
                    />
                  </g>
                );
              })
            )}
          </motion.svg>
        )}
      </AnimatePresence>
    </div>
  );
}
