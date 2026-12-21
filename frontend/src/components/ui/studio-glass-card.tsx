import type { ComponentPropsWithRef } from "react";
import { GlassCard } from "@/components/liquid-glass/glass-card";

type StudioGlassCardProps = ComponentPropsWithRef<"div"> & { surface?: "card" | "floating" };

export function StudioGlassCard({ surface = "card", ...props }: StudioGlassCardProps) {
  return <GlassCard data-studio-card={surface} data-glass-skip={surface === "floating" ? "" : undefined} {...props} />;
}
