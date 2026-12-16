import { Bar, BarTitle } from "@/components/shell/Bar";

/** Place the snout crop on each video (Task 4 fills this). */
export function Snout() {
  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)_62px]">
      <Bar>
        <BarTitle>Click the snout</BarTitle>
      </Bar>
      <div className="bg-stage" />
      <div className="border-t border-line" />
    </section>
  );
}
