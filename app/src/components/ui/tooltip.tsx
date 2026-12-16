import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useState } from "react";
import type * as React from "react";
import { cn } from "@/lib/utils";

export const TooltipProvider = TooltipPrimitive.Provider;

/**
 * A short tooltip on any element. Wrap disabled buttons in a span so they still get one.
 * Without `content` it never opens, but keeps the same element tree, so a child whose
 * tooltip comes and goes is not remounted.
 */
export function Tooltip({
  content,
  children,
  side = "top",
  className,
}: {
  content: React.ReactNode;
  children: React.ReactNode;
  side?: "top" | "right" | "bottom" | "left";
  className?: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <TooltipPrimitive.Root open={!!content && open} onOpenChange={setOpen}>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side={side}
          sideOffset={6}
          className={cn(
            "z-50 max-w-[280px] rounded-md border border-line bg-raise px-2 py-1 text-[11.5px] text-text",
            className,
          )}
        >
          {content}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
