import type * as React from "react";
import { cn } from "@/lib/utils";

export function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "h-[28px] w-full min-w-0 rounded-md border border-line bg-bg px-2 text-[12.5px] text-text outline-none placeholder:text-faint focus:border-accent focus-visible:outline-none aria-invalid:border-poor",
        className,
      )}
      {...props}
    />
  );
}
