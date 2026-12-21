import * as React from "react";
import { GlassInput, type GlassInputProps } from "@/components/liquid-glass/glass-input";
import { cn } from "@/lib/utils";

export interface InputProps extends Omit<GlassInputProps, "ref" | "start"> {
  leadingIcon?: React.ReactNode;
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, inputClassName, leadingIcon, clearable = false, ...props }, ref) => (
    <GlassInput
      ref={ref}
      className={cn(
        "w-full min-w-0 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--border-focus)]",
        className
      )}
      inputClassName={cn("placeholder:text-current/65!", inputClassName)}
      start={leadingIcon ? <span aria-hidden="true">{leadingIcon}</span> : undefined}
      clearable={clearable}
      {...props}
    />
  )
);
Input.displayName = "Input";
