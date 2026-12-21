import * as React from "react";
import { GlassButton, type GlassButtonProps, type GlassButtonSize } from "@/components/liquid-glass/glass-button";
import { cn } from "@/lib/utils";

type ButtonVariant = "primary" | "glass" | "subtle" | "danger" | "dangerSolid";
type ButtonSize = "xs" | "sm" | "md" | "lg" | "icon";

const sizes: Record<ButtonSize, GlassButtonSize> = {
  xs: "sm",
  sm: "sm",
  md: "md",
  lg: "md",
  icon: "sm",
};

const colors: Record<ButtonVariant, string> = {
  primary: "bg-[var(--action-primary-bg)] text-[var(--action-primary-fg)] hover:bg-[var(--action-primary-hover)]",
  glass: "",
  subtle: "",
  danger: "bg-[#9f1d27] text-white hover:bg-[#b42731] dark:bg-[#951a29] dark:hover:bg-[#ab2231]",
  dangerSolid: "bg-[#b91c1c] text-white hover:bg-[#cc2525]",
};

export interface ButtonProps extends Omit<GlassButtonProps, "size" | "ref"> {
  variant?: ButtonVariant;
  size?: ButtonSize;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "glass", size = "md", material, tint, ...props }, ref) => (
    <GlassButton
      ref={ref}
      size={sizes[size]}
      material={material ?? (colors[variant] ? "tinted" : "clear")}
      tint={tint ?? (variant === "subtle" ? 0.35 : undefined)}
      className={cn(colors[variant], size === "icon" && "size-8 px-0!", className)}
      {...props}
    />
  )
);
Button.displayName = "Button";
