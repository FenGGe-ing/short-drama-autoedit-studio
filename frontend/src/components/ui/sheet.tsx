import * as React from "react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { GlassCard } from "@/components/liquid-glass/glass-card";
import { cn } from "@/lib/utils";

export const Sheet = DialogPrimitive.Root;
export const SheetTrigger = DialogPrimitive.Trigger;
export const SheetClose = DialogPrimitive.Close;

export const SheetContent = React.forwardRef<
  React.ComponentRef<typeof DialogPrimitive.Content>,
  React.ComponentPropsWithoutRef<typeof DialogPrimitive.Content>
>(({ className, children, onPointerDownOutside, onInteractOutside, ...props }, ref) => (
  <DialogPrimitive.Portal>
    <DialogPrimitive.Overlay data-glass-skip="" className="studio-overlay z-50 bg-[var(--glass-overlay)] backdrop-blur-sm" />
    <DialogPrimitive.Content
      ref={ref}
      asChild
      onPointerDownOutside={(event) => {
        if ((event.target as HTMLElement | null)?.closest(".studio-toaster")) {
          event.preventDefault();
          return;
        }
        onPointerDownOutside?.(event);
      }}
      onInteractOutside={(event) => {
        if ((event.target as HTMLElement | null)?.closest(".studio-toaster")) {
          event.preventDefault();
          return;
        }
        onInteractOutside?.(event);
      }}
      {...props}
    >
      <GlassCard data-glass-skip="" blur={10.25} className={cn(
        "studio-sheet z-50 flex w-full max-w-[460px] flex-col rounded-[24px] p-6 focus:outline-none", className
      )}>
        {children}
        <DialogPrimitive.Close asChild>
          <Button size="icon" aria-label="关闭详情" className="absolute right-4 top-4">
            <X className="h-4 w-4" />
          </Button>
        </DialogPrimitive.Close>
      </GlassCard>
    </DialogPrimitive.Content>
  </DialogPrimitive.Portal>
));
SheetContent.displayName = "SheetContent";

export const SheetTitle = React.forwardRef<
  React.ComponentRef<typeof DialogPrimitive.Title>,
  React.ComponentPropsWithoutRef<typeof DialogPrimitive.Title>
>(({ className, ...props }, ref) => (
  <DialogPrimitive.Title
    ref={ref}
    className={cn("text-[16px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]", className)}
    {...props}
  />
));
SheetTitle.displayName = "SheetTitle";

export const SheetDescription = React.forwardRef<
  React.ComponentRef<typeof DialogPrimitive.Description>,
  React.ComponentPropsWithoutRef<typeof DialogPrimitive.Description>
>(({ className, ...props }, ref) => (
  <DialogPrimitive.Description
    ref={ref}
    className={cn("text-[12.5px] text-[var(--text-secondary)]", className)}
    {...props}
  />
));
SheetDescription.displayName = "SheetDescription";
