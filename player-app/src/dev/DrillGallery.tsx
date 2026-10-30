import { DrillDemo } from "../components/DrillDemo";
import { allDrills } from "../data/edge";

// Dev only (/dev/drills): every drill demo on one page, for design QA.

export default function DrillGallery() {
  return (
    <main className="page">
      <h1 className="t-headline">Drill demos</h1>
      <div className="dev-drills">
        {allDrills().map(({ block, session, drill }, i) => (
          <figure key={`${block}-${session}-${drill.name}-${i}`} className="card card-pad dev-drill">
            <DrillDemo demo={drill.demo} label={drill.how} />
            <figcaption>
              <strong>{drill.name}</strong>
              <span className="t-small">
                {block} · {session} · {drill.demo.kind}
              </span>
            </figcaption>
          </figure>
        ))}
      </div>
    </main>
  );
}
