import { Switch as GlassSwitch, type SwitchProps as GlassSwitchProps } from "@/components/liquid-glass/controls/Switch";
import { useAppStore } from "@/store/appStore";
import { cn } from "@/lib/utils";

type SwitchProps = Omit<GlassSwitchProps, "onChange" | "theme"> & {
  onCheckedChange?: GlassSwitchProps["onChange"];
  className?: string;
};

export function Switch({ onCheckedChange, className, ...props }: SwitchProps) {
  const { theme } = useAppStore();
  return (
    <div className={cn(
      "studio-switch min-w-0 [&>div]:flex [&>div]:w-full [&>div>label]:min-w-0 [&>div>label]:flex-1",
      "[&>div>label>span:first-child]:text-[var(--text-primary)]! [&>div>label>span:nth-child(2)]:text-[var(--text-secondary)]!",
      className
    )}>
      <GlassSwitch size="sm" labelSide="left" theme={theme} onChange={onCheckedChange} {...props} />
    </div>
  );
}
