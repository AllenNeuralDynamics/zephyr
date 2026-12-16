import { Bar, BarTitle } from "@/components/shell/Bar";

/** Choose the videos and the checkpoint (Task 4 fills this). */
export function Videos() {
  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Choose your videos</BarTitle>
      </Bar>
      <div className="bg-stage" />
    </section>
  );
}
