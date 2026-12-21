export function WindowBackdrop() {
  return (
    <div
      aria-hidden="true"
      className="window-glass-plate pointer-events-none absolute inset-0 z-0 overflow-hidden"
    >
      <div className="liquid-tint-layer" />
      <div className="glass-noise" />
    </div>
  );
}
