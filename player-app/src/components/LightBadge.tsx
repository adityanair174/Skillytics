import { LIGHT_LABEL, type Light } from "../data/trust";

export function LightBadge({ light, label, title }: { light: Light; label?: string; title?: string }) {
  return (
    <span className={`light light--${light}`} title={title}>
      <i aria-hidden="true" />
      {label ?? LIGHT_LABEL[light]}
    </span>
  );
}
