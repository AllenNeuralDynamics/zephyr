import { cva, type VariantProps } from "class-variance-authority";
import { Slot } from "radix-ui";
import type * as React from "react";
import { cn } from "@/lib/utils";

// The mock's `.b`, `.b.pri`, `.b.ic`, menu `.m` and `.link`.
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md border text-[12.5px] leading-[1.4] transition-colors disabled:pointer-events-none disabled:opacity-45 [&_svg]:pointer-events-none [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default: "border-line bg-raise text-text hover:border-faint aria-pressed:border-accent aria-pressed:text-accent",
        primary: "border-accent bg-accent font-semibold text-on-accent hover:brightness-110",
        danger: "border-poor bg-poor font-semibold text-bg hover:brightness-110",
        ghost: "border-transparent bg-transparent text-dim hover:bg-raise hover:text-text",
        link: "border-0 bg-transparent p-0 text-accent hover:underline",
      },
      size: {
        default: "h-[28px] px-[11px]",
        icon: "h-[28px] w-[28px] px-0",
        sm: "h-[22px] px-2 text-[11.5px]",
        none: "",
      },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);

export type ButtonProps = React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & { asChild?: boolean };

export function Button({ className, variant, size, asChild = false, type, ...props }: ButtonProps) {
  const Comp = asChild ? Slot.Root : "button";
  return (
    <Comp
      data-slot="button"
      type={asChild ? undefined : (type ?? "button")}
      className={cn(buttonVariants({ variant, size: variant === "link" ? "none" : size }), className)}
      {...props}
    />
  );
}

export { buttonVariants };
