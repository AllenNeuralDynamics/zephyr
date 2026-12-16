import { Bar, BarTitle } from "@/components/shell/Bar";

/** Review each video's trace and quality (Task 4 fills this). */
export function Review() {
  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)_58px]">
      <Bar>
        <BarTitle>Breathing</BarTitle>
      </Bar>
      <div />
      <div className="border-t border-line" />
    </section>
  );
}
