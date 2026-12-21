export function ScoreSourceMark({ id, code }: { id: string; code?: string }) {
  if (!code) return null;
  return (
    <span data-score-source-id={id} data-score-source-code={code} title={`源时间线 ID ${id}`}
      className="max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono-code text-[11px] leading-tight text-[var(--text-secondary)] [overflow-wrap:anywhere]">
      <span className="sr-only">源时间线 ID {id}</span>
      <span aria-hidden="true">{code}</span>
    </span>
  );
}
