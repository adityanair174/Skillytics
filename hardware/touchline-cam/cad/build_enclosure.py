#!/usr/bin/env python3
"""Build the Skillytics Touchline Cam v2 from spec/touchline_cam.json.

One command writes everything a printer and the pipeline need, into --out
(default hardware/touchline-cam/cad/out):

  parts/<part>.stl, parts/<part>.step   every printed part, already in its print orientation
  assembly_head.step, assembly_mount.step   printed parts + electronics/pole envelopes, in place
  fit_report.json / fit_report.md       every check below, pass/fail
  print_guide.md                        orientation, material, supports, walls, infill per part
  derived.json                          numbers the Anatomy figure and the docs read
  rig_geometry.yaml                     design extrinsics for the pipeline (cam0 left, cam1 right)

Checks (the build exits non-zero if any fails):
  printed parts vs electronics, printed parts vs each other, field of view of both cameras,
  camera modules lift straight out of the bench, cover drops straight onto a built chassis,
  every screw's holes line up and every screw driven from below has room for the driver,
  every part is one valid solid and fits a 220 mm bed, clamp fits 30-102 mm wide poles,
  head clears the pole over the whole pan/tilt range. Overhang areas in print orientation are
  reported per part (render/shoot.mjs print:<part> shows where they are).

    python hardware/touchline-cam/cad/build_enclosure.py

Shaded renders of the parts and the rig: hardware/touchline-cam/render/ (three.js, headless Chromium).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import cadquery as cq
from cadquery import Solid, Vector

HERE = pathlib.Path(__file__).resolve().parent
SPEC_PATH = HERE.parent / "spec" / "touchline_cam.json"
S = json.loads(SPEC_PATH.read_text())

B, F, C, PI, PM = S["body"], S["front"], S["cameras"], S["pi5"], S["pole_mount"]
CLR = S["print"]["clearance"]
R_OUT = B["front_radius"]
R_IN = R_OUT - B["wall"]
TOP = B["top_z"]
ROOF_IN = TOP - B["roof"]
FLOOR = B["floor"]
HALF = F["visor_half_angle"] - math.degrees(CLR / R_OUT)
CUT = F["visor_half_angle"]
J = F["joint"]
GAP = J["gap"]
Z_LO = F["skirt_top_z"]  # centre of the skirt / band joint
Z_HI = F["visor_top_z"]  # centre of the band / brow joint
R_LAND = R_OUT - J["land"]
R_LINER = R_IN - CLR - J["liner_t"]


# ---------------------------------------------------------------- primitives


def box(x0, x1, y0, y1, z0, z1) -> Solid:
    return Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, Vector(x0, y0, z0))


def cyl_z(cx, cy, r, z0, z1) -> Solid:
    return Solid.makeCylinder(r, z1 - z0, Vector(cx, cy, z0), Vector(0, 0, 1))


def cyl_along(p, d, r, length) -> Solid:
    return Solid.makeCylinder(r, length, Vector(*p), Vector(*d))


def cone_z(cx, cy, r0, r1, z0, z1) -> Solid:
    return Solid.makeCone(r0, r1, z1 - z0, Vector(cx, cy, z0), Vector(0, 0, 1))


def rot_z(shape, deg):
    return shape.rotate(Vector(0, 0, 0), Vector(0, 0, 1), deg)


def fuse(*shapes):
    base = shapes[0]
    rest = [s for s in shapes[1:] if s is not None]
    return base.fuse(*rest).clean() if rest else base


def cut(base, *tools):
    tools = [t for t in tools if t is not None]
    return base.cut(*tools).clean() if tools else base


def polar(theta_deg, r):
    t = math.radians(theta_deg)
    return (r * math.sin(t), r * math.cos(t))


def d_plan(R, rear_y, rr, inset=0.0, z0=0.0) -> cq.Workplane:
    R = R - inset
    rear = rear_y + inset
    rr = max(rr - inset, 0.6)
    c45 = math.cos(math.radians(45))
    return (
        cq.Workplane("XY", origin=(0, 0, z0))
        .moveTo(R, 0)
        .lineTo(R, rear + rr)
        .threePointArc((R - rr + rr * c45, rear + rr - rr * c45), (R - rr, rear))
        .lineTo(-R + rr, rear)
        .threePointArc((-R + rr - rr * c45, rear + rr - rr * c45), (-R, rear + rr))
        .lineTo(-R, 0)
        .threePointArc((0, R), (R, 0))
        .close()
    )


def d_solid(R, rear_y, rr, z0, z1, inset=0.0, front_y=0.0) -> Solid:
    sol = d_plan(R, rear_y - front_y, rr, inset, z0).extrude(z1 - z0).val()
    return sol.translate(Vector(0, front_y, 0)) if front_y else sol


def sector(r_in, r_out, th0, th1, z0, z1) -> Solid:
    tm = (th0 + th1) / 2
    wp = cq.Workplane("XY", origin=(0, 0, z0))
    if r_in > 0:
        wp = (
            wp.moveTo(*polar(th0, r_in))
            .lineTo(*polar(th0, r_out))
            .threePointArc(polar(tm, r_out), polar(th1, r_out))
            .lineTo(*polar(th1, r_in))
            .threePointArc(polar(tm, r_in), polar(th0, r_in))
            .close()
        )
    else:
        wp = wp.moveTo(0, 0).lineTo(*polar(th0, r_out)).threePointArc(polar(tm, r_out), polar(th1, r_out)).close()
    return wp.extrude(z1 - z0).val()


def slot_y(cx, y0, y1, w, z0, z1) -> Solid:
    return cq.Workplane("XY", origin=(cx, (y0 + y1) / 2, z0)).slot2D(y1 - y0, w, angle=90).extrude(z1 - z0).val()


def rounded_rect_along_y(cx, cz, w, h, r, y0, y1) -> Solid:
    plane = cq.Plane(origin=(cx, y1, 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    return cq.Workplane(plane).center(0, cz).rect(w, h).extrude(y1 - y0).edges("|Y").fillet(r).val()


def hex_prism(cx, cy, af, z0, z1) -> Solid:
    return cq.Workplane("XY", origin=(cx, cy, z0)).polygon(6, af / math.cos(math.radians(30))).extrude(z1 - z0).val()


def hex_along_y(cx, cz, af, y0, y1, flats_on_x=False) -> Solid:
    a = math.radians(30 if flats_on_x else 0)
    plane = cq.Plane(origin=(cx, y0, cz), xDir=(math.cos(a), 0, math.sin(a)), normal=(0, 1, 0))
    return cq.Workplane(plane).polygon(6, af / math.cos(math.radians(30))).extrude(y1 - y0).val()


def ring_band(R, rear_y, rr, depth, z0, z1, keep_front=False) -> Solid:
    band = cut(d_solid(R, rear_y, rr, z0, z1), d_solid(R, rear_y, rr, z0 - 1, z1 + 1, inset=depth))
    if keep_front:
        return band
    return cut(band, sector(0, R + 3, -CUT, CUT, z0 - 2, z1 + 2))


def cone_r(z0, r0, z1, r1) -> Solid:
    """Frustum about the z axis: radius r0 at height z0, r1 at z1."""
    return Solid.makeCone(r0, r1, z1 - z0, Vector(0, 0, z0), Vector(0, 0, 1))


def ring_z(r0, r1, z0, z1) -> Solid:
    return cut(cyl_z(0, 0, r1, z0, z1), cyl_z(0, 0, r0, z0 - 1, z1 + 1))


def chamfer_top_edge(z_edge, c) -> Solid:
    """Tool that takes a 45-degree chamfer c off the outer top edge (at z_edge) of the front arc."""
    return cut(cyl_z(0, 0, R_OUT + 2, z_edge - c, z_edge + 1), cone_r(z_edge - c, R_OUT, z_edge + 1, R_OUT - c - 1))


def chamfer_bottom_edge(z_edge, c) -> Solid:
    """Tool that takes a 45-degree chamfer c off the outer bottom edge (at z_edge) of the front arc."""
    return cut(cyl_z(0, 0, R_OUT + 2, z_edge - 1, z_edge + c), cone_r(z_edge - 1, R_OUT - c - 1, z_edge + c, R_OUT))


def scarf_cone(z_land) -> Solid:
    """Points inside the 45-degree scarf whose flat land (r >= R_LAND) sits at z_land: r < z + k."""
    k = R_LAND - z_land
    return cone_r(R_LINER - 2 - k, R_LINER - 2, R_OUT + 3 - k, R_OUT + 3)


# ------------------------------------------------------------ camera numbers


def camera_numbers():
    pcb, lens = C["pcb"], C["lens"]
    lens_len = lens["holder_h"] + lens["barrel_len"] + lens["cap_len"]
    a_board_front = C["lens_front_radius"] - lens_len
    z_bot = C["lens_axis_z"] - pcb["lens_from_bottom"]
    return {
        "lens_len": lens_len,
        "a_board_front": a_board_front,
        "a_board_back": a_board_front - pcb["t"],
        "a_plate_back": a_board_front + C["standoff"],
        "a_plate_front": a_board_front + C["standoff"] + C["plate_t"],
        "z_board_bot": z_bot,
        "z_board_top": z_bot + pcb["h"],
        "holes": [
            (sx * pcb["holes_dx"] / 2, z_bot + pcb["h"] - pcb["holes_top_inset"] - dz)
            for dz in (0.0, pcb["holes_dy"])
            for sx in (-1, 1)
        ],
    }


CAM = camera_numbers()
YAWS = {"cam0": -C["toe_out"], "cam1": C["toe_out"]}


def to_cam(shape, yaw):
    return rot_z(shape, -yaw)


def axis_of(yaw):
    return (math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), 0.0)


def port_z():
    pc = S["pichondria"]
    return pc["pcb_bottom_z"] + pc["pcb"][2] + pc["port"]["h"] / 2


# ---------------------------------------------------------- mount numbers

PAN = tuple(S["foot"]["tripod_at"])
Z_FOOT = -S["foot"]["h"]
Z_PLAT = Z_FOOT - PM["ball_head"]["height"]
POLE_Y = PAN[1] - PM["pan_offset"]
Y_SAD = POLE_Y + PM["saddle"]["t"]
Z_SAD = (Z_PLAT - PM["saddle"]["h"], Z_PLAT)
Z_ROD = (Z_SAD[0] + Z_SAD[1]) / 2
ROD_X = PM["rod"]["spacing"] / 2
PLAT_R = PM["platform"]["d"] / 2


# ------------------------------------------------------------- printed parts


def window_edges(body) -> list:
    """Edges where the lens windows break through the outer face of the visor band."""
    out = []
    for e in body.Edges():
        pts = [e.positionAt(t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        if all(abs(math.hypot(p.x, p.y) - R_OUT) < 0.02 and Z_LO + 2 < p.z < Z_HI - 2 for p in pts):
            out.append(e)
    return out


def make_bench() -> Solid:
    """Camera bench and visor band in one black part.

    The band sits on the skirt on a 45-degree scarf and carries a liner down inside the skirt to
    the chassis floor, so every layer of it prints on the one below (no supports, no mid-air edge).
    """
    tw = C["tunnel_wall"]
    thw, thh = C["tunnel_half_w"], C["tunnel_half_h"]
    foot = S["bench_foot"]
    z_foot_top = foot["z"][1]
    zl = C["lens_axis_z"]
    z_top = Z_HI - GAP / 2
    win = C["window"]
    la = J["liner_half_angle"]
    parts = [sector(R_LINER, R_OUT, -HALF, HALF, Z_LO - 3, z_top), sector(R_LINER, R_IN - CLR, -la, la, FLOOR, Z_LO)]
    cuts = []
    for yaw in YAWS.values():
        parts.append(to_cam(box(-thw - tw, thw + tw, CAM["a_plate_back"], R_OUT + 2, z_foot_top, z_top), yaw))
        for u, zh in CAM["holes"]:
            parts.append(to_cam(cyl_along((u, CAM["a_board_front"], zh), (0, 1, 0), 2.25, C["standoff"] + 0.01), yaw))
        inner = box(-thw, thw, CAM["a_plate_front"], R_OUT + 6, zl - thh, z_top + 1).intersect(
            cyl_z(0, 0, R_IN, zl - thh - 1, z_top + 2)
        )
        cuts.append(to_cam(inner, yaw))
        sw = C["slot_half_w"]
        cuts.append(
            to_cam(
                box(
                    -sw,
                    sw,
                    CAM["a_board_front"] - 0.5,
                    CAM["a_plate_front"] + 0.5,
                    zl - C["slot_bottom_below_axis"],
                    z_top + 1,
                ),
                yaw,
            )
        )
        cuts.append(to_cam(rounded_rect_along_y(0, zl, win["w"], win["h"], win["r"], 40, R_OUT + 8), yaw))
        for u, zh in CAM["holes"]:
            cuts.append(
                to_cam(
                    cyl_along((u, CAM["a_board_front"] - 0.1, zh), (0, 1, 0), C["pilot_d"] / 2, C["pilot_depth"] + 0.1),
                    yaw,
                )
            )
    parts.append(box(-2, 2, 24, R_IN, FLOOR, z_top).intersect(cyl_z(0, 0, R_IN, 0, 60)))
    plan = sector(0, R_IN - CLR, -90, 90, foot["z"][0], foot["z"][1]).intersect(box(-60, 60, foot["min_y"], 60, 0, 10))
    plan = cut(
        plan,
        box(foot["side_limit_x"], 60, 0, foot["side_limit_until_y"], 0, 10),
        box(-60, -foot["side_limit_x"], 0, foot["side_limit_until_y"], 0, 10),
    )
    parts.append(plan)
    bench_screws = S["base_screws"]["foot_to_bench"] + S["base_screws"]["bench_front"]
    for x, y in bench_screws:
        parts.append(cyl_z(x, y, S["bench_boss_d"] / 2, foot["z"][0], 10.0))
    body = cut(fuse(*parts), *cuts)
    for x, y in bench_screws:
        body = cut(body, cyl_z(x, y, 2.0, foot["z"][0] - 0.1, foot["z"][0] + 6.0))
    body = body.intersect(cyl_z(0, 0, R_OUT, foot["z"][0], z_top).intersect(box(-60, 60, 0, 60, 0, 60)))
    keep_out = cut(ring_z(R_IN - CLR, R_OUT + 2, FLOOR - 1, Z_LO + GAP / 2), scarf_cone(Z_LO + GAP / 2))
    c = J["chamfer"]
    body = cut(
        body,
        keep_out,
        box(18.0, 60, -5, 16.0, 0, 11.6),
        chamfer_bottom_edge(Z_LO + GAP / 2, c),
        chamfer_top_edge(z_top, c),
    )
    return body.chamfer(F["window_chamfer"], None, window_edges(body)).clean()


def make_cover() -> Solid:
    outer = d_plan(R_OUT, B["rear_y"], B["rear_corner_radius"]).extrude(TOP)
    outer = outer.faces(">Z").edges().chamfer(B["roof_edge_chamfer"]).faces("<Z").edges().chamfer(B["bottom_chamfer"])
    shell = cut(outer.val(), d_solid(R_OUT, B["rear_y"], B["rear_corner_radius"], -1, ROOF_IN, inset=B["wall"]))
    rib = S["cover_rib"]
    ribs = []
    for x, y in S["cover_screws"]:
        ribs.append(cyl_z(x, y, rib["d"] / 2, FLOOR, FLOOR + rib["h"]))
        ribs.append(cone_z(x, y, rib["d"] / 2, 0.3, FLOOR + rib["h"], FLOOR + rib["h"] + rib["cone_h"]))
    shell = fuse(
        shell, *[r.intersect(d_solid(R_OUT, B["rear_y"], B["rear_corner_radius"], 0, TOP, inset=0.5)) for r in ribs]
    )
    brow = Z_HI + GAP / 2
    tools = [
        sector(R_IN - 3, R_OUT + 2, -CUT, CUT, -1, brow),
        chamfer_bottom_edge(brow, J["chamfer"]).intersect(sector(0, R_OUT + 3, -CUT, CUT, brow - 2, brow + 2)),
    ]
    v = S["vents"]
    for x in v["exhaust_slots_x"]:
        tools.append(slot_y(x, v["exhaust_y"][0], v["exhaust_y"][1], v["slot_w"], ROOF_IN - 1, TOP + 1))
    for x, y in S["cap"]["posts"]:
        tools.append(cyl_z(x, y, 1.7, ROOF_IN - 1, TOP + 1))
    for x, y in S["cover_screws"]:
        tools.append(cyl_z(x, y, 2.0, FLOOR - 0.1, FLOOR + rib["h"]))
    rp = S["rear_port"]
    top = port_z() + S["pichondria"]["port"]["h"] / 2 + rp["clear_above"]
    tools.append(
        rounded_rect_along_y(
            rp["x"], (top - 3) / 2, rp["notch_w"], top + 3, 2.0, B["rear_y"] - 1, B["rear_y"] + B["wall"] + 1
        )
    )
    rv = F["reveal"]
    for zr in F["reveal_z"]:
        tools.append(
            ring_band(
                R_OUT, B["rear_y"], B["rear_corner_radius"], rv["depth"], zr - rv["height"] / 2, zr + rv["height"] / 2
            )
        )
    hl = F["halo"]
    tools.append(
        ring_band(
            R_OUT,
            B["rear_y"],
            B["rear_corner_radius"],
            hl["channel_d"],
            hl["z"] - hl["channel_h"] / 2,
            hl["z"] + hl["channel_h"] / 2,
        )
    )
    for x, _ in hl["leds"]:
        tools.append(
            cyl_along((x, B["rear_y"] + hl["channel_d"] - 0.2, hl["z"]), (0, 1, 0), hl["led_d"] / 2, B["wall"])
        )
    return cut(shell, *tools)


def make_halo() -> Solid:
    hl = F["halo"]
    gap = 0.1
    z0, z1 = hl["z"] - hl["strip_h"] / 2, hl["z"] + hl["strip_h"] / 2
    band = cut(
        d_solid(R_OUT, B["rear_y"], B["rear_corner_radius"], z0, z1, inset=gap),
        d_solid(R_OUT, B["rear_y"], B["rear_corner_radius"], z0 - 1, z1 + 1, inset=gap + hl["strip_t"]),
    )
    return cut(band, sector(0, R_OUT + 3, -CUT - 0.6, CUT + 0.6, z0 - 2, z1 + 2))


def make_chassis() -> Solid:
    inset = B["wall"] + CLR
    plate = fuse(
        d_solid(R_OUT, B["rear_y"], B["rear_corner_radius"], 0, FLOOR, inset=inset),
        sector(0, R_OUT, -HALF, HALF, 0, FLOOR),
    )
    z_skirt = Z_LO - GAP / 2
    skirt = cut(
        sector(R_IN, R_OUT, -HALF, HALF, FLOOR - 0.01, z_skirt),
        scarf_cone(z_skirt),
        chamfer_top_edge(z_skirt, J["chamfer"]),
    )
    parts = [plate, skirt]
    for hx, hy in PI["holes"]:
        x, y = board_to_world(hx, hy)
        parts.append(cyl_z(x, y, S["pi_bosses"]["d"] / 2, FLOOR - 0.01, PI["pcb_bottom_z"]))
    pc, cr = S["pichondria"], S["pichondria_cradle"]
    half = pc["pcb"][0] / 2
    y0, y1 = pc["board_y"]
    for side in (-1, 1):
        xin = pc["centre_x"] + side * (half + CLR)
        xout = xin + side * cr["rail_w"]
        parts.append(box(min(xin, xout), max(xin, xout), y0 + 2, y1 - 2, FLOOR - 0.01, FLOOR + cr["rail_h"]))
        xl = pc["centre_x"] + side * (half - cr["ledge"])
        parts.append(box(min(xin, xl), max(xin, xl), y0 + 2, y1 - 2, FLOOR - 0.01, pc["pcb_bottom_z"]))
    rp = S["rear_port"]
    tw2 = rp["notch_w"] / 2 - rp["tongue_gap"]
    parts.append(box(rp["x"] - tw2, rp["x"] + tw2, B["rear_y"] + 0.05, B["rear_y"] + inset + 0.2, 0, rp["tongue_top"]))
    cb, bs = S["chassis_boss"], S["base_screws"]
    for x, y in bs["foot_to_chassis"]:
        parts.append(cyl_z(x, y, cb["d"] / 2, FLOOR - 0.01, cb["top_z"]))
    body = fuse(*parts)
    tools = []
    pb = S["pi_bosses"]
    for hx, hy in PI["holes"]:
        x, y = board_to_world(hx, hy)
        tools.append(cyl_z(x, y, pb["hole_d"] / 2, PI["pcb_bottom_z"] - pb["hole_depth"], PI["pcb_bottom_z"] + 0.1))
    csk = S["countersink"]["d"] / 2
    for x, y in S["cover_screws"] + bs["bench_front"]:
        tools.append(cyl_z(x, y, 1.7, -0.1, FLOOR + 0.1))
        tools.append(cone_z(x, y, csk, 1.7, -0.01, csk - 1.7))
    for x, y in bs["foot_to_bench"]:
        tools.append(cyl_z(x, y, 1.7, -0.1, FLOOR + 0.1))
    for x, y in bs["foot_to_chassis"]:
        tools.append(cyl_z(x, y, 2.0, -0.1, cb["insert_hole_depth"]))
    v = S["vents"]
    for x in v["intake_slots_x"]:
        tools.append(slot_y(x, v["intake_y"][0], v["intake_y"][1], v["slot_w"], -1, FLOOR + 1))
    bc = B["bottom_chamfer"]
    edge = cut(
        cyl_z(0, 0, R_OUT + 2, -1, bc), Solid.makeCone(R_OUT - bc - 1, R_OUT, bc + 1, Vector(0, 0, -1), Vector(0, 0, 1))
    )
    tools.append(edge.intersect(sector(0, R_OUT + 3, -HALF - 1, HALF + 1, -2, bc + 1)))
    return cut(body, *tools)


def make_cap() -> Solid:
    cp = S["cap"]
    z0 = TOP + cp["gap"]
    z1 = z0 + cp["t"]
    plate = (
        d_plan(cp["front_radius"], cp["rear_y"] - cp["front_centre_y"], cp["rear_corner_radius"], 0, z0)
        .extrude(cp["t"])
        .faces(">Z")
        .edges()
        .chamfer(cp["top_chamfer"])
        .val()
    )
    plate = plate.translate(Vector(0, cp["front_centre_y"], 0))
    parts = [plate]
    for x, y in cp["posts"]:
        parts.append(cyl_z(x, y, cp["post_d"] / 2, TOP, z0 + 0.01))
    lv = cp["level"]
    parts.append(cyl_z(lv["at"][0], lv["at"][1], lv["cup_d"] / 2, z1 - lv["depth"] - 1.2, z0 + 0.01))
    body = fuse(*parts)
    tools = [cyl_z(lv["at"][0], lv["at"][1], lv["d"] / 2, z1 - lv["depth"], z1 + 1)]
    for x, y in cp["posts"]:
        tools.append(cyl_z(x, y, 2.0, TOP - 0.1, TOP + 7.0))
    body = cut(body, *tools)
    try:
        text = (
            cq.Workplane("XY", origin=(0, 30.0, z1))
            .text(cp["wordmark"], 5.0, -0.6, combine=False, halign="center", valign="center", kind="bold")
            .val()
        )
        body = cut(body, text)
    except Exception as err:  # font backends vary; the wordmark is cosmetic
        print("wordmark skipped:", err)
    return body


def make_foot() -> Solid:
    ft = S["foot"]
    hw, nw, h = ft["bottom_w"] / 2, ft["neck_w"] / 2, ft["h"]
    prof = [
        (-hw, -h),
        (hw, -h),
        (hw, -h + ft["vertical"]),
        (nw, -h + ft["vertical"] + ft["bevel"]),
        (nw, 0),
        (-nw, 0),
        (-nw, -h + ft["vertical"] + ft["bevel"]),
        (-hw, -h + ft["vertical"]),
    ]
    plane = cq.Plane(origin=(0, ft["y"][1], 0), xDir=(1, 0, 0), normal=(0, -1, 0))
    body = cq.Workplane(plane).polyline(prof).close().extrude(ft["y"][1] - ft["y"][0]).val()
    tx, ty = ft["tripod_at"]
    tools = [hex_prism(tx, ty, 11.1 + 0.3, -5.9, 0.1), cyl_z(tx, ty, 3.3, -h - 0.1, 0.1)]
    cbore = ft["counterbore"]
    for x, y in S["base_screws"]["foot_to_bench"] + S["base_screws"]["foot_to_chassis"]:
        tools.append(cyl_z(x, y, 1.7, -h - 0.1, 0.1))
        tools.append(cyl_z(x, y, cbore["d"] / 2, -h - 0.1, -h + cbore["depth"]))
    return cut(body, *tools)


def soft_slab(x0, x1, y0, y1, z0, z1, r, c) -> Solid:
    """Box with its edges along y rounded (r) and every other edge chamfered (c)."""
    return cq.Workplane("XY").add(box(x0, x1, y0, y1, z0, z1)).edges("|Y").fillet(r).edges("not |Y").chamfer(c).val()


def make_saddle() -> Solid:
    """Saddle plate on the pole face, with a paddle arm that carries the ball head 80 mm forward."""
    sw, ch = PM["saddle"]["w"] / 2, 1.2
    plate = soft_slab(-sw, sw, POLE_Y, Y_SAD, Z_SAD[0], Z_SAD[1], 6, ch)
    aw, t = PM["arm"]["w"] / 2, PM["platform"]["t"]
    root = Y_SAD - 3.0  # buried in the plate so the arm's chamfers stop inside it
    front = PAN[1] + PLAT_R
    # plan: the root, flaring on tangents into the round platform
    dx, dy = aw - PAN[0], root - PAN[1]
    dist = math.hypot(dx, dy)
    ang = math.atan2(dy, dx) + math.acos(PLAT_R / dist)
    tx, ty = PAN[0] + PLAT_R * math.cos(ang), PAN[1] + PLAT_R * math.sin(ang)
    plan = (
        cq.Workplane("XY", origin=(0, 0, Z_PLAT - 40))
        .moveTo(-aw, root)
        .lineTo(aw, root)
        .lineTo(tx, ty)
        .threePointArc((PAN[0], front), (2 * PAN[0] - tx, ty))
        .close()
        .extrude(40.5)
        .val()
    )
    # side profile: flat top, a deep seat round the bolt, then a concave sweep down to the root
    zr, zt = Z_PLAT - PM["arm"]["depth_root"], Z_PLAT - PM["arm"]["depth_tip"]
    side = (
        cq.Workplane(cq.Plane(origin=(-PLAT_R - 3, 0, 0), xDir=(0, 1, 0), normal=(1, 0, 0)))
        .moveTo(root, Z_PLAT)
        .lineTo(front + 2, Z_PLAT)
        .lineTo(front + 2, Z_PLAT - t)
        .lineTo(PAN[1] + 14, Z_PLAT - t)
        .lineTo(PAN[1] + 6, zt)
        .lineTo(PAN[1] - 12, zt)
        .threePointArc(((PAN[1] - 12 + root) / 2, (zt + zr) / 2 + 3), (root, zr))
        .close()
        .extrude(2 * PLAT_R + 6)
        .val()
    )
    arm = plan.intersect(side)
    arm = arm.chamfer(ch, None, [e for e in arm.Edges() if min(e.positionAt(k).y for k in (0, 0.5, 1)) > root + 0.5])
    body = fuse(plate, arm)
    tools = []
    for sx in (-1, 1):
        tools.append(cyl_along((sx * ROD_X, POLE_Y - 1, Z_ROD), (0, 1, 0), 4.2, PM["saddle"]["t"] + 2))
    tools.append(cyl_z(PAN[0], PAN[1], 4.9, Z_PLAT - 20, Z_PLAT + 1))
    tools.append(hex_prism(PAN[0], PAN[1], 14.3 + 0.3, Z_PLAT - 30, Z_PLAT - t + 0.5))
    tools.append(cyl_along((-PLAT_R - 3, Y_SAD + 16, Z_PLAT - 14), (1, 0, 0), PM["tether_d"] / 2, 2 * PLAT_R + 6))
    return cut(body, *tools)


def make_bar(depth=None) -> Solid:
    d = PM["demo_pole"]["d"] if depth is None else depth
    bw, bt, bh = PM["bar"]["w"] / 2, PM["bar"]["t"], PM["bar"]["h"] / 2
    y1 = POLE_Y - d
    body = soft_slab(-bw, bw, y1 - bt, y1, Z_ROD - bh, Z_ROD + bh, 6, 1.2)
    tools = [cyl_along((sx * ROD_X, y1 - bt - 1, Z_ROD), (0, 1, 0), 4.3, bt + 2) for sx in (-1, 1)]
    tools += [
        hex_along_y(sx * ROD_X, Z_ROD, 13.0 + 0.3, y1 - bt - 0.1, y1 - bt + 6.8, flats_on_x=True) for sx in (-1, 1)
    ]
    pw = PM["pad"]["w"] / 2  # the pad stays inside the rods
    tools.append(box(-pw, pw, y1 - PM["pad"]["recess"], y1 + 0.1, Z_ROD - bh + 6, Z_ROD + bh - 6))
    return cut(body, *tools)


def place_knob(knob, sx) -> Solid:
    """A star knob on the saddle's front face, nut side against the saddle (tightened from the pitch side)."""
    return knob.rotate(Vector(0, 0, 0), Vector(1, 0, 0), -90).translate(Vector(sx * ROD_X, Y_SAD, Z_ROD))


def knob_outline(n, r_lobe_centre, r_lobe, r_valley) -> cq.Workplane:
    """Star-knob outline: n round lobes joined by concave valleys, every joint tangent (so it chamfers)."""
    h = math.pi / n
    d = r_lobe_centre * math.cos(h) + math.sqrt((r_lobe + r_valley) ** 2 - (r_lobe_centre * math.sin(h)) ** 2)

    def lobe(i):
        a = 2 * h * i
        return (r_lobe_centre * math.cos(a), r_lobe_centre * math.sin(a)), a

    def valley(i):
        a = 2 * h * i + h
        return (d * math.cos(a), d * math.sin(a)), a

    def touch(lc, vc):
        dx, dy = vc[0] - lc[0], vc[1] - lc[1]
        k = r_lobe / math.hypot(dx, dy)
        return (lc[0] + dx * k, lc[1] + dy * k)

    wp = cq.Workplane("XY").moveTo(*touch(lobe(0)[0], valley(-1)[0]))
    for i in range(n):
        (lc, la), (vc, va), (nc, _) = lobe(i), valley(i), lobe(i + 1)
        wp = wp.threePointArc((lc[0] + r_lobe * math.cos(la), lc[1] + r_lobe * math.sin(la)), touch(lc, vc))
        wp = wp.threePointArc((vc[0] - r_valley * math.cos(va), vc[1] - r_valley * math.sin(va)), touch(nc, vc))
    return wp.close()


def make_knob() -> Solid:
    kd, kt = PM["knob"]["d"], PM["knob"]["t"]
    r_lobe = 7.0
    star = (
        knob_outline(PM["knob"]["lobes"], kd / 2 - r_lobe, r_lobe, 5.0)
        .extrude(kt)
        .faces(">Z or <Z")
        .edges()
        .chamfer(1.0)
        .val()
    )
    boss = cq.Workplane("XY", origin=(0, 0, kt - 0.5)).circle(9.0).extrude(6.5).faces(">Z").edges().chamfer(1.0).val()
    return cut(fuse(star, boss), cyl_z(0, 0, 4.2, -1, kt + 7), hex_prism(0, 0, 13.0 + 0.3, -0.1, 6.8))


def make_coupon() -> Solid:
    zl = C["lens_axis_z"] - S["bench_foot"]["z"][1] + 2.4
    sw = C["slot_half_w"]
    base = box(-40, 40, -24, 24, 0, 2.4)
    wall = box(
        -C["tunnel_half_w"] - 2,
        C["tunnel_half_w"] + 2,
        9,
        9 + C["plate_t"],
        2.4,
        2.4 + F["visor_top_z"] - S["bench_foot"]["z"][1],
    )
    stand = [
        cyl_along((u, 9 - C["standoff"], zh - S["bench_foot"]["z"][1] + 2.4), (0, 1, 0), 2.25, C["standoff"] + 0.01)
        for u, zh in CAM["holes"]
    ]
    ft = S["foot"]
    hw, nw = ft["bottom_w"] / 2, ft["neck_w"] / 2
    prof = [
        (-nw, 2.4),
        (nw, 2.4),
        (nw, 2.4 + ft["h"] - ft["vertical"] - ft["bevel"]),
        (hw, 2.4 + ft["h"] - ft["vertical"]),
        (hw, 2.4 + ft["h"]),
        (-hw, 2.4 + ft["h"]),
        (-hw, 2.4 + ft["h"] - ft["vertical"]),
        (-nw, 2.4 + ft["h"] - ft["vertical"] - ft["bevel"]),
    ]
    tail = (
        cq.Workplane(cq.Plane(origin=(0, -6, 0), xDir=(1, 0, 0), normal=(0, -1, 0)))
        .polyline(prof)
        .close()
        .extrude(16)
        .val()
    )
    pb = S["pi_bosses"]
    bosses = [
        cyl_z(-33, 17, pb["d"] / 2, 2.4, 9),
        cyl_z(-22, 17, 4.0, 2.4, 9),
        cyl_z(-30, -16, 9, 2.4, 10.4),
        cyl_z(30, -14, 8, 2.4, 8.9),
    ]
    body = fuse(base, wall, tail, *stand, *bosses)
    tools = [box(-sw, sw, 8, 13, zl - C["slot_bottom_below_axis"], 60)]
    tools += [
        cyl_along(
            (u, 9 - C["standoff"] - 0.1, zh - S["bench_foot"]["z"][1] + 2.4),
            (0, 1, 0),
            C["pilot_d"] / 2,
            C["pilot_depth"] + 0.1,
        )
        for u, zh in CAM["holes"]
    ]
    tools += [cyl_z(-33, 17, pb["hole_d"] / 2, 3, 9.5), cyl_z(-22, 17, 2.0, 3, 9.5)]  # M2.5 and M3 heat-set inserts
    csk = S["countersink"]["d"] / 2
    tools += [
        cyl_z(22, 17, 1.7, -1, 3.5),
        cone_z(22, 17, csk, 1.7, -0.01, csk - 1.7),
    ]  # M3 countersunk, as under the chassis
    tools += [cyl_z(-30, -16, 4.2, -1, 12), hex_prism(-30, -16, 13.3, 10.4 - 6.8, 10.5)]  # M8 rod and captured nut
    tools += [cyl_z(30, -14, 3.3, -1, 10), hex_prism(30, -14, 11.1 + 0.3, 8.9 - 5.9, 9.0)]  # 1/4-20 nut, as in the foot
    return cut(body, *tools)


# ------------------------------------------------------------- electronics


def board_to_world(xb, yb):
    return PI["pcie_end_x"] - xb, PI["hdmi_edge_y"] - yb


def board_box(xr, yr, z0, z1):
    xa, ya = board_to_world(xr[0], yr[0])
    xb, yb = board_to_world(xr[1], yr[1])
    return box(min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb), z0, z1)


def components() -> dict[str, Solid]:
    out = {}
    z_pcb0 = PI["pcb_bottom_z"]
    z_pcb1 = z_pcb0 + PI["pcb"][2]
    pcb = board_box((0, PI["pcb"][0]), (0, PI["pcb"][1]), z_pcb0, z_pcb1)
    for hx, hy in PI["holes"]:
        x, y = board_to_world(hx, hy)
        pcb = cut(pcb, cyl_z(x, y, PI["hole_d"] / 2, z_pcb0 - 1, z_pcb1 + 1))
    out["pi5.pcb"] = pcb
    out["pi5.underside"] = cut(
        board_box((6, 79), (6, 50), z_pcb0 - 1.5, z_pcb0),
        *[cyl_z(*board_to_world(hx, hy), 4.0, z_pcb0 - 2, z_pcb0 + 1) for hx, hy in PI["holes"]],
    )
    for name, p in PI["parts"].items():
        out[f"pi5.{name}"] = board_box(p["x"], p["y"], z_pcb1, z_pcb1 + p["h"])
    ac = S["active_cooler"]
    out["cooler"] = board_box(ac["board_x"], ac["board_y"], z_pcb1, z_pcb1 + ac["size"][2])
    hat = S["m2_hat"]
    z_hat0 = z_pcb1 + hat["spacer"]
    z_hat1 = z_hat0 + hat["pcb"][2]
    out["hat.pcb"] = board_box((0, hat["pcb"][0]), (-0.25, hat["pcb"][1] - 0.25), z_hat0, z_hat1)
    out["hat.header"] = board_box(
        PI["parts"]["gpio"]["x"], PI["parts"]["gpio"]["y"], z_pcb1 + PI["parts"]["gpio"]["h"], z_hat0
    )
    out["hat.pins"] = board_box(PI["parts"]["gpio"]["x"], (51.5, 53.5), z_hat1, z_hat1 + hat["header_pin_above"])
    ssd = hat["ssd"]
    out["hat.ssd"] = board_box(ssd["board_x"], ssd["board_y"], z_hat1, z_hat1 + ssd["size"][2])
    for hx, hy in PI["holes"]:
        x, y = board_to_world(hx, hy)
        out[f"hat.spacer.{hx:.0f}.{hy:.0f}"] = cyl_z(x, y, 2.5, z_pcb1, z_hat0)
    out["pcie_flex"] = board_box((-3.0, -0.5), (19.0, 37.0), z_pcb1, z_hat1 + 2.0)
    pc = S["pichondria"]
    half = pc["pcb"][0] / 2
    cx = pc["centre_x"]
    y0, y1 = pc["board_y"]
    zb = pc["pcb_bottom_z"]
    zt = zb + pc["pcb"][2]
    out["pichondria.pcb"] = box(cx - half, cx + half, y0, y1, zb, zt)
    out["pichondria.parts"] = box(cx - half + 1, cx + half - 1, y0 + 6, y1 - 6, zt, zt + pc["parts_h"])
    pt = pc["port"]
    out["pichondria.in"] = box(
        cx - pt["w"] / 2, cx + pt["w"] / 2, y0 - pt["overhang"], y0 - pt["overhang"] + pt["depth"], zt, zt + pt["h"]
    )
    out["pichondria.out"] = box(
        cx - pt["w"] / 2, cx + pt["w"] / 2, y1 + pt["overhang"] - pt["depth"], y1 + pt["overhang"], zt, zt + pt["h"]
    )
    for name, yaw in YAWS.items():
        pcbd, lens = C["pcb"], C["lens"]
        w2 = pcbd["w"] / 2
        con = pcbd["ffc_connector"]
        zl = C["lens_axis_z"]
        a1 = CAM["a_board_front"] + lens["holder_h"]
        out[f"{name}.pcb"] = to_cam(
            box(-w2, w2, CAM["a_board_back"], CAM["a_board_front"], CAM["z_board_bot"], CAM["z_board_top"]), yaw
        )
        out[f"{name}.ffc_conn"] = to_cam(
            box(
                -con["w"] / 2,
                con["w"] / 2,
                CAM["a_board_back"] - con["t"],
                CAM["a_board_back"],
                CAM["z_board_bot"],
                CAM["z_board_bot"] + con["h"],
            ),
            yaw,
        )
        holder = box(
            -lens["holder"] / 2,
            lens["holder"] / 2,
            CAM["a_board_front"],
            a1,
            zl - lens["holder"] / 2,
            zl + lens["holder"] / 2,
        )
        barrel = cyl_along((0, a1, zl), (0, 1, 0), lens["barrel_d"] / 2, lens["barrel_len"])
        capl = cyl_along((0, a1 + lens["barrel_len"], zl), (0, 1, 0), lens["cap_d"] / 2, lens["cap_len"])
        out[f"{name}.lens"] = to_cam(fuse(holder, barrel, capl), yaw)
    return out


def mount_components(pole_w=None, pole_d=None) -> dict[str, Solid]:
    w = PM["demo_pole"]["w"] if pole_w is None else pole_w
    d = PM["demo_pole"]["d"] if pole_d is None else pole_d
    bh = PM["ball_head"]
    out = {
        "pole": cut(
            box(-w / 2, w / 2, POLE_Y - d, POLE_Y, Z_SAD[0] - 120, TOP + 40),
            box(-w / 2 + 3, w / 2 - 3, POLE_Y - d + 3, POLE_Y - 3, Z_SAD[0] - 121, TOP + 41),
        ),
        "ball_head.base": fuse(
            cq.Workplane("XY", origin=(PAN[0], PAN[1], Z_PLAT))
            .circle(bh["base_d"] / 2)
            .extrude(14)
            .faces(">Z")
            .edges()
            .chamfer(2)
            .val(),
            cyl_z(PAN[0], PAN[1], bh["ball_d"] / 2 + 1, Z_PLAT + 13.9, Z_PLAT + bh["ball_z"] - 2),
        ),
        "ball_head.ball": Solid.makeSphere(
            bh["ball_d"] / 2, Vector(PAN[0], PAN[1], Z_PLAT + bh["ball_z"]), angleDegrees1=-90, angleDegrees2=90
        ),
        "ball_head.stem": cyl_z(PAN[0], PAN[1], 6.0, Z_PLAT + bh["ball_z"], Z_FOOT - bh["clamp"][2] + 0.5),
        "ball_head.clamp": fuse(
            soft_slab(
                PAN[0] - bh["clamp"][0] / 2,
                PAN[0] + bh["clamp"][0] / 2,
                PAN[1] - bh["clamp"][1] / 2,
                PAN[1] + bh["clamp"][1] / 2,
                Z_FOOT - bh["clamp"][2],
                Z_FOOT,
                3,
                0.8,
            ),
            cyl_along((PAN[0] + bh["clamp"][0] / 2 - 0.5, PAN[1], Z_FOOT - bh["clamp"][2] / 2), (1, 0, 0), 7.0, 9.0),
        ),
    }
    for sx in (-1, 1):
        y0 = POLE_Y - d - PM["bar"]["t"] - 5
        out[f"rod.{'L' if sx < 0 else 'R'}"] = cyl_along(
            (sx * ROD_X, y0, Z_ROD), (0, 1, 0), PM["rod"]["d"] / 2, Y_SAD + PM["knob"]["t"] + 9 - y0
        )
    return out


# ------------------------------------------------------------- checks


def volume(shape) -> float:
    try:
        return float(shape.Volume())
    except Exception:
        return 0.0


def overlap(a, b) -> float:
    try:
        return volume(a.intersect(b))
    except Exception:
        return -1.0


def frustum(yaw, depth=160.0):
    o = C["optics"]
    hx = math.tan(math.radians(o["hfov"] / 2 + 2))
    hz = math.tan(math.radians(o["vfov"] / 2 + 2))
    diag = math.tan(math.radians(o["dfov"] / 2 + 1))
    phi = math.atan2(hz, hx)
    dirs = []
    for sx, sz in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
        dirs.append((sx * diag * math.cos(phi), sz * diag * math.sin(phi)) if sx and sz else (sx * hx, sz * hz))
    a0 = C["lens_front_radius"] - C["pupil_behind_front"]
    zc = C["lens_axis_z"]

    def ring(t):
        return cq.Wire.makePolygon([Vector(u * t, a0 + t, zc + w * t) for u, w in dirs], close=True)

    return to_cam(Solid.makeLoft([ring(3.0), ring(depth)], True), yaw)


def pupil(yaw):
    a0 = C["lens_front_radius"] - C["pupil_behind_front"]
    ax = axis_of(yaw)
    return (ax[0] * a0, ax[1] * a0, C["lens_axis_z"])


def head_corners():
    cp = S["cap"]
    xs = (-cp["front_radius"], cp["front_radius"])
    ys = (cp["rear_y"], cp["front_centre_y"] + cp["front_radius"])
    zs = (Z_FOOT, TOP + cp["gap"] + cp["t"])
    return [(x, y, z) for x in xs for y in ys for z in zs]


def sweep_clearance():
    """Smallest gap between the head and the pole face over the pan/tilt range of the ball head."""
    centre = (PAN[0], PAN[1], Z_PLAT + PM["ball_head"]["ball_z"])
    worst = (1e9, None)
    for yaw in range(-int(PM["yaw_range"]), int(PM["yaw_range"]) + 1, 5):
        for tilt in range(0, int(PM["tilt_range"]) + 1, 5):
            cy_, sy_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
            for x, y, z in head_corners():
                px, py, pz = x - centre[0], y - centre[1], z - centre[2]
                py, pz = py * ct + pz * st, -py * st + pz * ct
                px, py = px * cy_ - py * sy_, px * sy_ + py * cy_
                gap = (py + centre[1]) - POLE_Y
                if gap < worst[0]:
                    worst = (gap, (yaw, tilt))
    return worst


def print_orient(name, shp):
    if name in ("cover", "cap"):
        shp = shp.rotate(Vector(0, 0, 0), Vector(1, 0, 0), 180)
    elif name in ("saddle", "bar"):
        shp = shp.rotate(Vector(0, 0, 0), Vector(1, 0, 0), 90)
    bb = shp.BoundingBox()
    return shp.translate(Vector(-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin))


def overhangs(shp, limit_deg=50.0):
    """Downward-facing area (mm2) in print orientation: steeper than limit_deg from vertical, and flat ceilings
    (within 10 deg of horizontal: bridges or unsupported spans; see them with render/shoot.mjs print:<part>)."""
    verts, tris = shp.tessellate(0.08, 0.2)
    pts = [(v.x, v.y, v.z) for v in verts]
    steep = 0.0
    flat = 0.0
    lim = -math.sin(math.radians(limit_deg))
    for a, b, c in tris:
        pa, pb, pc = pts[a], pts[b], pts[c]
        if min(pa[2], pb[2], pc[2]) < 0.25:
            continue
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        n = math.sqrt(nx * nx + ny * ny + nz * nz)
        if n == 0:
            continue
        area = n / 2
        if nz / n < -0.985:
            flat += area
        elif nz / n < lim:
            steep += area
    return round(steep, 1), round(flat, 1)


PRINT = {
    "chassis": ("bottom face down", "no", 3, 25, "white"),
    "cover": ("roof down (flip it)", "no", 3, 20, "white"),
    "bench": ("foot down", "no (13 mm bridge over each lens window)", 3, 30, "black"),
    "cap": ("top down (flip it)", "no", 3, 20, "white"),
    "foot": ("wide face down", "no", 5, 60, "black"),
    "halo": ("flat, as exported", "no", 2, 100, "clear / natural PETG"),
    "saddle": ("pole face down", "no", 5, 45, "white"),
    "bar": ("back face down", "no", 5, 45, "white"),
    "knob": ("flat, print 2", "no", 4, 40, "black"),
    "coupon": ("flat - print this first", "no", 3, 20, "any"),
}


# ------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "out"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)

    print("building parts…")
    head = {
        "chassis": make_chassis(),
        "cover": make_cover(),
        "bench": make_bench(),
        "cap": make_cap(),
        "foot": make_foot(),
        "halo": make_halo(),
    }
    mount = {"saddle": make_saddle(), "bar": make_bar()}
    knob = make_knob()
    coupon = make_coupon()
    comps = components()
    mcomps = mount_components()

    print("checking…")
    rep = {"interference": [], "part_vs_part": [], "fov": {}, "parts": {}, "checks": {}}
    for pname, pshape in head.items():
        for cname, cshape in comps.items():
            v = overlap(pshape, cshape)
            if v > 0.05 or v < 0:
                rep["interference"].append({"part": pname, "component": cname, "mm3": round(v, 2)})
    knobs_placed = {f"knob.{'L' if sx < 0 else 'R'}": place_knob(knob, sx) for sx in (-1, 1)}
    for pname, pshape in {**mount, **knobs_placed}.items():
        for cname, cshape in mcomps.items():
            v = overlap(pshape, cshape)
            if v > 0.05 or v < 0:
                rep["interference"].append({"part": pname, "component": cname, "mm3": round(v, 2)})
    allp = {**head, **mount, **knobs_placed}
    names = list(allp)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            v = overlap(allp[a], allp[b])
            if v > 0.05 or v < 0:
                rep["part_vs_part"].append({"a": a, "b": b, "mm3": round(v, 2)})
    for cam, yaw in YAWS.items():
        fr = frustum(yaw)
        hits = {
            p: round(v, 3)
            for p in ("bench", "cover", "cap", "chassis", "foot", "halo", "saddle")
            if (v := overlap(fr, allp[p])) > 0.01 or v < 0
        }
        rep["fov"][cam] = {"yaw_deg": yaw, "vignetting_mm3": hits, "clear": not hits}
    service = {}
    for cam, yaw in YAWS.items():
        lens = C["lens"]
        a1 = CAM["a_board_front"] + lens["holder_h"]
        a2 = a1 + lens["barrel_len"]
        zl = C["lens_axis_z"]
        lift = 45.0
        con = C["pcb"]["ffc_connector"]
        sweep = [
            box(
                -C["pcb"]["w"] / 2,
                C["pcb"]["w"] / 2,
                CAM["a_board_back"],
                CAM["a_board_front"],
                CAM["z_board_bot"],
                CAM["z_board_top"] + lift,
            ),
            box(
                -con["w"] / 2,
                con["w"] / 2,
                CAM["a_board_back"] - con["t"],
                CAM["a_board_back"],
                CAM["z_board_bot"],
                CAM["z_board_bot"] + con["h"] + lift,
            ),
            box(
                -lens["holder"] / 2,
                lens["holder"] / 2,
                CAM["a_board_front"],
                a1,
                zl - lens["holder"] / 2,
                zl + lens["holder"] / 2 + lift,
            ),
            box(
                -lens["barrel_d"] / 2,
                lens["barrel_d"] / 2,
                a1,
                a2,
                zl - lens["barrel_d"] / 2,
                zl + lens["barrel_d"] / 2 + lift,
            ),
            box(
                -lens["cap_d"] / 2,
                lens["cap_d"] / 2,
                a2,
                a2 + lens["cap_len"],
                zl - lens["cap_d"] / 2,
                zl + lens["cap_d"] / 2 + lift,
            ),
        ]
        hit = sum(max(overlap(to_cam(sw, yaw), head["bench"]), 0) for sw in sweep)
        service[cam] = round(hit, 3)
    rep["checks"]["camera_lift_out"] = {
        "mm": 45,
        "bench_overlap_mm3": service,
        "pass": all(v < 0.05 for v in service.values()),
    }
    blocked = {}
    for cname, cshape in comps.items():
        bb = cshape.BoundingBox()
        hit = overlap(box(bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin - 60, bb.zmax), head["cover"])
        if hit > 0.05:
            blocked[cname] = round(hit, 2)
    lid = fuse(head["cover"], head["halo"])
    for h in range(0, 61, 2):  # the bench is in place before the cover goes on
        hit = overlap(lid.translate(Vector(0, 0, h)), head["bench"])
        if hit > 0.05:
            blocked[f"bench@{h}mm"] = round(hit, 2)
    rep["checks"]["cover_drop"] = {"mm": 60, "blocked_by": blocked, "pass": not blocked}
    reach = {}
    bs, ft = S["base_screws"], S["foot"]
    stack = fuse(head["chassis"], head["bench"], head["foot"], head["cover"])
    screws = [
        (xy, -ft["h"] + ft["counterbore"]["depth"], bs["foot_screw_len"])
        for xy in bs["foot_to_bench"] + bs["foot_to_chassis"]
    ]
    screws += [(xy, 0.0, bs["csk_screw_len"]) for xy in S["cover_screws"] + bs["bench_front"]]
    for (x, y), z0, length in screws:
        shank = overlap(cyl_z(x, y, 1.45, z0, z0 + length), stack)  # every hole on the screw's line lines up
        if shank > 0.05:
            reach[f"M3 x {length:.0f} at ({x:.0f}, {y:.0f}): holes misaligned"] = round(shank, 2)
        if z0 >= 0:  # driven from under the chassis: the driver must clear the foot and the mount
            driver = overlap(cyl_z(x, y, 3.5, -150, -0.01), fuse(head["foot"], *mount_components().values()))
            if driver > 0.05:
                reach[f"M3 x {length:.0f} at ({x:.0f}, {y:.0f}): no driver access"] = round(driver, 2)
    rep["checks"]["screw_access"] = {"blocked": reach, "pass": not reach}
    pole_ok = {}
    for w, d in (
        (PM["pole_range"]["w"][0], PM["pole_range"]["d"][0]),
        (PM["demo_pole"]["w"], PM["demo_pole"]["d"]),
        (PM["pole_range"]["w"][1], PM["pole_range"]["d"][1]),
    ):
        mc = mount_components(w, d)
        bar = make_bar(d)
        clash = overlap(mc["pole"], fuse(mc["rod.L"], mc["rod.R"]))
        clash2 = overlap(mc["pole"], bar) + overlap(mc["pole"], mount["saddle"])
        pole_ok[f"{w:.0f}x{d:.0f}"] = {
            "rods_vs_pole_mm3": round(clash, 2),
            "plates_vs_pole_mm3": round(clash2, 2),
            "pass": clash < 0.05 and clash2 < 0.05,
        }
    rep["checks"]["pole_range"] = {"poles": pole_ok, "pass": all(v["pass"] for v in pole_ok.values())}
    gap, at = sweep_clearance()
    rep["checks"]["head_vs_pole"] = {
        "min_gap_mm": round(gap, 1),
        "worst_pan_tilt_deg": at,
        "yaw_range": PM["yaw_range"],
        "tilt_range": PM["tilt_range"],
        "pass": gap > 3.0,
    }
    every = {**head, **mount, "knob": knob, "coupon": coupon}
    for name, shp in every.items():
        placed = print_orient(name, shp)
        bb = placed.BoundingBox()
        vol = volume(shp)
        steep, flat = overhangs(placed)
        mat = PRINT[name]
        grams = vol / 1000 * S["print"]["density_g_cm3"] * min(1.0, 0.25 + mat[3] / 100 * 0.75)
        rep["parts"][name] = {
            "valid": bool(shp.isValid()),
            "solids": len(shp.Solids()),
            "volume_cm3": round(vol / 1000, 1),
            "mass_g": round(grams, 1),
            "print_bbox_mm": [round(bb.xlen, 1), round(bb.ylen, 1), round(bb.zlen, 1)],
            "fits_220_bed": max(bb.xlen, bb.ylen) <= 220 and bb.zlen <= 250,
            "overhang_over_50deg_mm2": steep,
            "flat_ceiling_mm2": flat,
            "orientation": mat[0],
            "supports": mat[1],
            "walls": mat[2],
            "infill_pct": mat[3],
            "colour": mat[4],
            "qty": 2 if name == "knob" else 1,
        }
        cq.exporters.export(cq.Workplane().add(placed), str(out / "parts" / f"{name}.step"))
        cq.exporters.export(
            cq.Workplane().add(placed), str(out / "parts" / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1
        )
    rep["checks"]["parts_valid"] = {
        "pass": all(p["valid"] and p["solids"] == 1 and p["fits_220_bed"] for p in rep["parts"].values())
    }
    ok = (
        not rep["interference"]
        and not rep["part_vs_part"]
        and all(f["clear"] for f in rep["fov"].values())
        and all(c["pass"] for c in rep["checks"].values())
    )
    rep["ok"] = ok

    o = C["optics"]
    p0, p1 = pupil(YAWS["cam0"]), pupil(YAWS["cam1"])
    rec, pw = S["recording"], S["power"]
    gb_per_h = rec["streams"] * rec["mbps_each"] * 3600 / 8 / 1000
    load_w = (pw["pi5_typical_w"] + pw["nvme_w"] + pw["cameras_w"]) / pw["converter_eff"]
    v = S["vents"]
    slot_area = lambda w, length: w * (length - w) + math.pi * (w / 2) ** 2  # noqa: E731
    derived = {
        "coverage_deg": o["hfov"] + 2 * C["toe_out"],
        "overlap_deg": o["hfov"] - 2 * C["toe_out"],
        "baseline_mm": round(math.dist(p0, p1), 2),
        "pupils": {"cam0": [round(c, 3) for c in p0], "cam1": [round(c, 3) for c in p1]},
        "axes": {k: [round(c, 5) for c in axis_of(y)] for k, y in YAWS.items()},
        "camera": CAM,
        "head_mm": [
            2 * S["cap"]["front_radius"],
            round(S["cap"]["front_centre_y"] + S["cap"]["front_radius"] - S["cap"]["rear_y"], 1),
            round(TOP + S["cap"]["gap"] + S["cap"]["t"], 1),
        ],
        "body_mm": [2 * R_OUT, R_OUT - B["rear_y"], TOP],
        "printed_mass_g": round(sum(p["mass_g"] * p["qty"] for n, p in rep["parts"].items() if n != "coupon"), 1),
        "record_gb_per_hour": round(gb_per_h, 2),
        "ssd_hours": round(rec["ssd_gb"] / gb_per_h, 1),
        "load_w": round(load_w, 1),
        "battery_hours": round(pw["bank_wh"] * pw["bank_usable"] / load_w, 1),
        "vents_mm2": {
            "intake": round(len(v["intake_slots_x"]) * slot_area(v["slot_w"], v["intake_y"][1] - v["intake_y"][0])),
            "exhaust": round(len(v["exhaust_slots_x"]) * slot_area(v["slot_w"], v["exhaust_y"][1] - v["exhaust_y"][0])),
        },
        "port_z": port_z(),
        "mount": {
            "pan_axis": PAN,
            "pole_face_y": POLE_Y,
            "z_platform": Z_PLAT,
            "z_saddle": Z_SAD,
            "z_rod": Z_ROD,
            "rod_x": ROD_X,
            "head_vs_pole_min_gap_mm": round(gap, 1),
        },
    }
    (out / "derived.json").write_text(json.dumps(derived, indent=2))
    (out / "fit_report.json").write_text(json.dumps(rep, indent=2))
    write_fit_md(out / "fit_report.md", rep, derived)
    write_print_guide(out / "print_guide.md", rep)
    write_rig_yaml(out / "rig_geometry.yaml", derived)

    print("assemblies…")
    white, black = (0.95, 0.94, 0.91), (0.12, 0.12, 0.13)
    colour = {
        "chassis": white,
        "cover": white,
        "cap": (0.97, 0.96, 0.93),
        "bench": black,
        "foot": black,
        "halo": (0.85, 0.9, 0.95),
        "saddle": white,
        "bar": white,
    }
    asm = cq.Assembly(name="touchline_cam_head")
    for name, shp in head.items():
        asm.add(shp, name=name, color=cq.Color(*colour[name]))
    for name, shp in comps.items():
        col = (0.10, 0.45, 0.25) if "pcb" in name else (0.55, 0.56, 0.58)
        asm.add(shp, name=f"ref.{name}", color=cq.Color(*((0.05, 0.05, 0.06) if name.endswith("lens") else col)))
    asm.save(str(out / "assembly_head.step"))
    masm = cq.Assembly(name="touchline_cam_mount")
    for name, shp in mount.items():
        masm.add(shp, name=name, color=cq.Color(*colour[name]))
    for sx, tag in ((-1, "L"), (1, "R")):
        masm.add(place_knob(knob, sx), name=f"knob.{tag}", color=cq.Color(*black))
    for name, shp in mcomps.items():
        masm.add(shp, name=f"ref.{name}", color=cq.Color(0.6, 0.6, 0.62))
    masm.save(str(out / "assembly_mount.step"))

    summary = {
        "ok": ok,
        "interference": rep["interference"],
        "part_vs_part": rep["part_vs_part"],
        "fov": {k: v["clear"] for k, v in rep["fov"].items()},
        "checks": {k: v["pass"] for k, v in rep["checks"].items()},
    }
    print(json.dumps(summary, indent=1))
    if not ok:
        sys.exit(1)


def write_fit_md(path, rep, der):
    yes = lambda b: "pass" if b else "FAIL"  # noqa: E731
    lines = ["# Fit report", "", f"Overall: **{yes(rep['ok'])}**", ""]
    lines.append("## Printed parts vs electronics, pole, rods and ball head")
    lines += [f"- {i['part']} × {i['component']}: {i['mm3']} mm³" for i in rep["interference"]] or ["- no interference"]
    lines += ["", "## Printed parts vs each other"]
    lines += [f"- {i['a']} × {i['b']}: {i['mm3']} mm³" for i in rep["part_vs_part"]] or ["- no interference"]
    lines += ["", "## Field of view (102° × 67°, corners opened to the 120° diagonal, +2° margin)"]
    lines += [
        f"- {cam} (yaw {f['yaw_deg']:+.0f}°): {'clear' if f['clear'] else 'VIGNETTED ' + json.dumps(f['vignetting_mm3'])}"
        for cam, f in rep["fov"].items()
    ]
    c = rep["checks"]
    lines += ["", "## Assembly and service paths"]
    lines.append(
        f"- camera modules lift straight out of the bench ({c['camera_lift_out']['mm']} mm): {yes(c['camera_lift_out']['pass'])}"
    )
    lines.append(
        f"- cover drops straight onto a built chassis ({c['cover_drop']['mm']} mm): {yes(c['cover_drop']['pass'])}"
        + ("" if c["cover_drop"]["pass"] else f" — blocked by {c['cover_drop']['blocked_by']}")
    )
    lines.append(
        "- every screw's holes line up, and every screw driven from below has room for the driver: "
        + yes(c["screw_access"]["pass"])
        + ("" if c["screw_access"]["pass"] else f" — {c['screw_access']['blocked']}")
    )
    lines += ["", "## Pole clamp"]
    for k, v in c["pole_range"]["poles"].items():
        lines.append(f"- {k} mm pole: {yes(v['pass'])}")
    h = c["head_vs_pole"]
    lines.append(
        f"- head vs pole over pan ±{h['yaw_range']:.0f}° and tilt 0–{h['tilt_range']:.0f}° nose-down: min gap {h['min_gap_mm']} mm at pan/tilt {h['worst_pan_tilt_deg']} — {yes(h['pass'])}"
    )
    lines += [
        "",
        "## Parts, in print orientation",
        "",
        "| part | qty | valid | colour | print bbox mm | mass g | overhang >50° mm² | flat ceiling mm² |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, p in rep["parts"].items():
        lines.append(
            f"| {n} | {p['qty']} | {'yes' if p['valid'] and p['solids'] == 1 else 'NO'} | {p['colour']} | {' × '.join(str(x) for x in p['print_bbox_mm'])} | {p['mass_g']} | {p['overhang_over_50deg_mm2']} | {p['flat_ceiling_mm2']} |"
        )
    lines += [
        "",
        f"Coverage {der['coverage_deg']:.0f}°, overlap {der['overlap_deg']:.0f}°, baseline {der['baseline_mm']} mm. Head {' × '.join(str(x) for x in der['head_mm'])} mm. Printed mass ≈ {der['printed_mass_g']} g.",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_print_guide(path, rep):
    lines = [
        "# Print guide (generated)",
        "",
        "Every STL in `parts/` is already in its print orientation: load it and slice, no rotation needed.",
        "",
        "Material: PETG for everything (ASA if the camera lives outdoors for months). **Not PLA**: it softens near 55 °C in direct sun and the cameras would move.",
        "Common settings: 0.4 mm nozzle, 0.2 mm layers, 0.16 mm for the cap and cover top surfaces if your slicer has variable layers, seam aligned to the rear.",
        "",
        "| part | qty | colour | lay it | supports | walls | infill % | mass g | print bbox mm |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n, p in rep["parts"].items():
        lines.append(
            f"| {n} | {p['qty']} | {p['colour']} | {p['orientation']} | {p['supports']} | {p['walls']} | {p['infill_pct']} | {p['mass_g']} | {' × '.join(str(x) for x in p['print_bbox_mm'])} |"
        )
    lines += [
        "",
        "Print `coupon` first (under an hour). Check, before the long prints:",
        "1. A camera module drops into the U-slot, sits flat on its four bosses, and an M2 x 4 self-tapping screw bites in each 1.8 mm pilot.",
        "2. The dovetail locks in your ball head's Arca clamp with no rock.",
        "3. Heat-set inserts go in flush: M2.5 in the Pi-boss copy (3.6 mm hole), M3 in the 4.0 mm boss.",
        "4. An M3 countersunk screw sits flush in the countersink, a 1/4-20 nut drops into its pocket, an M8 nut presses into the hex pocket and an M8 rod passes its hole.",
        "If a fit is off, change the number in `spec/touchline_cam.json` and run the build again; every part follows.",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_rig_yaml(path, der):
    o = C["optics"]
    lines = [
        "# Design extrinsics of the Skillytics Touchline Cam v2 (generated by build_enclosure.py).",
        "# Rig frame: x right, y forward (toward the pitch), z up, metres; origin = midpoint of the two entrance pupils.",
        "# Camera frame: OpenCV convention (x right, y down, z along the optical axis).",
        "# Use as a prior and as a sanity check: a per-camera calibration whose relative yaw",
        "# differs from 2 x toe_out by more than ~1 deg means a camera has moved or a homography is wrong.",
        "rig:",
        f'  model: "{S["name"]} {S["version"]}"',
        f"  toe_out_deg: {C['toe_out']}",
        f"  relative_yaw_deg: {2 * C['toe_out']}",
        f"  baseline_m: {der['baseline_mm'] / 1000:.4f}",
        f"  coverage_deg: {der['coverage_deg']}",
        f"  overlap_deg: {der['overlap_deg']}",
        "cameras:",
    ]
    mid = [(a + b) / 2 for a, b in zip(der["pupils"]["cam0"], der["pupils"]["cam1"])]
    for cam, side in (("cam0", "left"), ("cam1", "right")):
        yaw = YAWS[cam]
        p = [(c - m) / 1000 for c, m in zip(der["pupils"][cam], mid)]
        ax = axis_of(yaw)
        right = (math.cos(math.radians(yaw)), -math.sin(math.radians(yaw)), 0.0)
        lines += [
            f"  {cam}:",
            f"    side: {side}",
            f"    yaw_deg: {yaw:+.1f}  # positive turns toward +x (right)",
            f"    position_m: [{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}]",
            "    # rows are the camera x, y, z axes expressed in the rig frame",
            f"    rotation_rig_from_camera_T: [[{right[0]:.6f}, {right[1]:.6f}, {right[2]:.6f}], [0.000000, 0.000000, -1.000000], [{ax[0]:.6f}, {ax[1]:.6f}, {ax[2]:.6f}]]",
            f"    hfov_deg: {o['hfov']}",
            f"    vfov_deg: {o['vfov']}",
        ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
