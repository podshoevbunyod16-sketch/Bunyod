import * as React from "react";
import { cn } from "@/lib/utils";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: "default" | "success" | "warning" | "danger";
}

export function Badge({ className, tone = "default", ...props }: BadgeProps) {
  const tones: Record<NonNullable<BadgeProps["tone"]>, string> = {
    default: "border-slate-700 bg-slate-800 text-slate-200",
    success: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
    warning: "border-amber-500/40 bg-amber-500/15 text-amber-300",
    danger: "border-rose-500/40 bg-rose-500/15 text-rose-300",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium",
        tones[tone],
        className
      )}
      {...props}
    />
  );
}
