import { cn } from "@/lib/utils";

/** The 42px bar at the top of a screen: a title, then controls. Use `<span className="flex-1" />` to push controls right. */
export function Bar({ className, children }: { className?: string; children: React.ReactNode }) {
  return (
    <div className={cn("chrome flex h-[42px] min-w-0 items-center gap-2.5 border-b border-line px-3", className)}>
      {children}
    </div>
  );
}

export function BarTitle({ children }: { children: React.ReactNode }) {
  return <h2 className="m-0 text-[14px] font-semibold whitespace-nowrap">{children}</h2>;
}
