import * as React from "react";
import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import { GlassCard } from "@/components/liquid-glass/glass-card";
import { cn } from "@/lib/utils";

export const TooltipProvider = TooltipPrimitive.Provider;
export const Tooltip = TooltipPrimitive.Root;
export const TooltipTrigger = TooltipPrimitive.Trigger;

export const TooltipContent = React.forwardRef<
  React.ComponentRef<typeof TooltipPrimitive.Content>,
  React.ComponentPropsWithoutRef<typeof TooltipPrimitive.Content>
>(({ className, sideOffset = 6, children, ...props }, ref) => (
  <TooltipPrimitive.Portal>
    <TooltipPrimitive.Content
      ref={ref}
      sideOffset={sideOffset}
      asChild
      {...props}
    >
      <GlassCard data-glass-skip="" className={cn(
        "studio-tooltip z-50 select-none rounded-full px-3 py-1.5 text-[12px] font-medium", className
      )}>
        {children}
      </GlassCard>
    </TooltipPrimitive.Content>
  </TooltipPrimitive.Portal>
));
TooltipContent.displayName = "TooltipContent";
