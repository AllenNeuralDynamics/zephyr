import { currentSet, resumeStep, useApp } from "@/store";
import { openProjectFolder } from "@/lib/project";
import { Tooltip } from "@/components/ui/tooltip";

function Choice({
  icon,
  title,
  sub,
  onClick,
  disabled,
}: {
  icon: React.ReactNode;
  title: string;
  sub: string;
  onClick?: () => void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="flex w-full items-center gap-3 rounded-lg border border-line bg-panel px-3.5 py-[13px] text-left text-[13.5px] text-text enabled:hover:border-accent disabled:opacity-55"
    >
      <span className="flex-none">{icon}</span>
      <span>
        {title}
        <span className="block text-[12px] text-dim">{sub}</span>
      </span>
    </button>
  );
}

export type WelcomeProps = {
  /** Open the folder browser to choose or create a project folder. */
  onChooseProject: () => void;
};

export function Welcome({ onChooseProject }: WelcomeProps) {
  const session = useApp((s) => s.session);
  const project = useApp((s) => s.project);
  const go = useApp((s) => s.go);
  const recent = (session?.recent ?? []).slice(0, 4);

  return (
    <section
      className="chrome grid h-full place-items-center"
      style={{ background: "radial-gradient(ellipse at 50% 40%, #16191D 0, var(--bg) 70%)" }}
    >
      <div className="grid w-[min(360px,90%)] gap-2">
        <h1 className="m-0 mb-1.5 text-[20px] font-semibold">I want to…</h1>
        <Choice
          icon={
            <svg width="26" height="20" viewBox="0 0 26 20" aria-hidden="true">
              <path d="M1 10c3 0 3-8 6-8s3 16 6 16 3-12 6-12 3 4 6 4" fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" />
            </svg>
          }
          title="Measure breathing in my videos"
          sub="Uses a ready-made network"
          onClick={() => (project ? go(resumeStep(currentSet(useApp.getState()))) : onChooseProject())}
        />
        <Tooltip content={<>Coming soon: use <code className="mono">zephyr gui</code> for now</>}>
          <span className="block" tabIndex={0}>
            <Choice
              disabled
              icon={
                <svg width="26" height="20" viewBox="0 0 26 20" aria-hidden="true">
                  <path d="M2 17 9 10l5 4 10-11" fill="none" stroke="var(--dim)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              }
              title="Train a network on my setup"
              sub="Needs recordings with a breathing sensor"
            />
          </span>
        </Tooltip>
        {recent.length > 0 && (
          <div className="mt-2.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-dim">
            Recent
            {recent.map((r) => (
              <button
                key={r.path}
                type="button"
                title={r.path}
                onClick={() => void openProjectFolder(r.path)}
                className="border-0 border-b border-solid border-faint bg-transparent p-0 text-text hover:border-accent"
              >
                {r.name}
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
