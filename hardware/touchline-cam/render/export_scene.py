"""Export the Touchline Cam parts, electronics and mount, in place, for render.html.

    python3 hardware/touchline-cam/render/export_scene.py

Writes render/scene/*.stl and render/scene.json (both generated, git-ignored).
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cad"))

import build_enclosure as be  # noqa: E402
import cadquery as cq  # noqa: E402

OUT = HERE / "scene"
OUT.mkdir(exist_ok=True)

KIND = {"chassis": "white", "cover": "white", "cap": "white", "bench": "black", "foot": "black", "halo": "halo"}


def kind_of(name):
    if name.endswith(".lens"):
        return "lens"
    if name.startswith(("pi5.pcb", "hat.pcb")):
        return "pcb"
    if name.endswith(".pcb"):
        return "pcb_black"
    if name == "cooler":
        return "alu"
    if name == "hat.ssd":
        return "ssd"
    if name.startswith("hat.spacer") or name == "hat.pins":
        return "brass"
    if name == "pcie_flex" or name.endswith("ffc_conn"):
        return "flex"
    return "metal"


def main():
    head = {n: getattr(be, f"make_{n}")() for n in KIND}
    knob = be.make_knob()
    mount = {
        "saddle": be.make_saddle(),
        "bar": be.make_bar(),
        "knobL": be.place_knob(knob, -1),
        "knobR": be.place_knob(knob, 1),
    }
    entries = []

    def put(name, shape, group, kind):
        cq.exporters.export(cq.Workplane().add(shape), str(OUT / f"{name}.stl"), tolerance=0.03, angularTolerance=0.08)
        entries.append({"name": name, "file": f"scene/{name}.stl", "group": group, "kind": kind})

    for name, shape in head.items():
        put(name, shape, "head", KIND[name])
    for name, shape in mount.items():
        put(name, shape, "mount", "black" if name.startswith("knob") else "white")
    for name, shape in be.components().items():
        put(name.replace(".", "_"), shape, "inside", kind_of(name))
    for name, shape in be.mount_components().items():
        put(
            name.replace(".", "_"),
            shape,
            "mount",
            "steel" if name == "pole" else "rod" if name.startswith("rod") else "dark",
        )
    (HERE / "scene.json").write_text(json.dumps({"entries": entries}, indent=1))
    print(len(entries), "meshes")


if __name__ == "__main__":
    main()
