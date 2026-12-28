"""Shared GLB export, volume-verified reload, and 4-panel sheet renderer for neon_jp monuments."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from .castle_plates import view

OUT = Path("build/neon-showcase/japanese")

# Rich traditional Japanese architectural palette
PALETTE = dict(
    # Stonework & site
    ishi="847d72",
    sangi="ada290",
    cellar="5a5248",
    threshold="9f927d",
    approach="b9ad9c",
    flagstone="9c9488",
    moss="556b47",
    water="3b667a",
    water_edge="4e7d8f",
    # Timber & joinery
    hashira="9b693c",
    shinbashira="c4884b",
    nuki="8e4b2c",
    kusabi="f0ae3a",
    kanawa_a="c68642",
    kanawa_b="8f5529",
    shachi_sen="f4bd46",
    ari_o="c68642",
    ari_me="864f27",
    keta="7d4b29",
    girder="724426",
    beam="7c4c2a",
    joist="98693e",
    board="c99864",
    walk="c79b68",
    tread="dea96d",
    string="744729",
    masu="be8142",
    hijiki="91532d",
    makito="d3964d",
    odaruki="a86434",
    sashi_hijiki="a64e2b",
    taruki="b58453",
    packing="8b5a34",
    hoop="2e3136",
    dark_wood="322925",
    sleeper="633c23",
    stilt="694228",
    brace="5a3822",
    truss="8a5a34",
    king="9d693c",
    spine="7d4e2a",
    # Cladding, plaster, lacquer & roofs
    plaster="f7f2e4",
    gable="f7f2e4",
    shitami="2b2c30",
    char="2c2d31",
    soot="38393e",
    kawara="465363",
    kawara_roll="364250",
    barge="323c49",
    ridge="283340",
    fascia="dcd2b8",
    renji="362a26",
    sill="4e3021",
    shoji="ede6d4",
    vermilion="b92f22",
    red="be3225",
    crimson="a7281e",
    white_lacquer="f8f5ec",
    black="242529",
    # Metals, gilt & sculpture
    gold="efb93d",
    shachi="ebb43c",
    bronze="5d5847",
    copper="4e7a69",
    lotus="e3ae3b",
    robe="565041",
    hair="2f3033",
    dais="8c8273",
    lantern="575447",
    coffer="c98f3b",
    screen="e8c35a",
    tatami="b6b178",
)


def export_glb(path: Path, builder, palette: dict[str, str] | None = None) -> int:
    """Export a `(role, trimesh)` stream to instanced GLB and return member count."""
    colors = {**PALETTE, **(palette or {})}
    scene = trimesh.Scene()
    materials, instances = {}, {}
    count = 0
    for i, (role, mesh) in enumerate(builder()):
        count += 1
        base = colors.get(role, "7c4c2a")
        if role in ("ishi", "kawara", "shitami", "flagstone"):
            shift = ((i * 17) % 15) - 7 if role == "ishi" else ((i * 13) % 9) - 4
            rgb_bytes = [max(0, min(255, c + shift)) for c in bytes.fromhex(base)]
            color = bytes(rgb_bytes).hex()
        else:
            color = base
        if color not in materials:
            metallic = 0.25 if role in ("gold", "shachi", "bronze", "hoop", "lantern") else 0.0
            roughness = 0.42 if role in ("gold", "shachi", "vermilion", "water") else 0.84
            materials[color] = trimesh.visual.material.PBRMaterial(
                baseColorFactor=list(bytes.fromhex(color + "ff")),
                metallicFactor=metallic,
                roughnessFactor=roughness,
            )
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[color])
        name = f"{path.stem}.{role}.{i}"
        origin = mesh.vertices[0].copy()
        mesh.apply_translation(-origin)
        signature = (color, mesh.vertices.round(6).tobytes(), mesh.faces.tobytes())
        transform = trimesh.transformations.translation_matrix(origin)
        if signature in instances:
            scene.graph.update(frame_to=name, matrix=transform, geometry=instances[signature])
        else:
            instances[signature] = name
            scene.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)
    return count


def reload_glb(path: Path):
    """Reload GLB, assert every unique mesh is a watertight volume, and shade triangles."""
    scene = trimesh.load_scene(path, process=False)
    triangles, colors, roles = [], [], []
    verified = set()
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        m = scene.geometry[key]
        if key not in verified:
            assert m.is_volume, f"Non-volume mesh in GLB: {node}"
            verified.add(key)
        triangles.append(trimesh.transform_points(m.vertices, matrix)[m.faces])
        colors.extend([m.visual.material.main_color[:3]] * len(m.faces))
        roles.extend([node.split(".")[1]] * len(m.faces))
    tri = np.concatenate(triangles)
    normals = trimesh.triangles.normals(tri)[0]
    shade = 0.58 + 0.48 * np.maximum(0.0, normals @ [-0.52, 0.74, -0.42])
    rgb = np.array(colors, dtype=float) * shade[:, None]
    print(f"{path.stem}: {len(triangles)} solid members; {len(tri)} triangles ({len(verified)} unique meshes)")
    return tri, rgb, np.array(roles)


def render_sheet(name: str, tri: np.ndarray, rgb: np.ndarray, views, filters, out_dir: Path = OUT) -> Path:
    """Render 4 high-res panels and assemble a labeled 1200x1260 comparison sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1200, 1260), "#202832")
    draw = ImageDraw.Draw(sheet)
    for i, (label, eye, center, span, cut) in enumerate(views):
        # Allow filter to return either boolean mask or (mask, tri_override, rgb_override)
        res = filters(i)
        if isinstance(res, tuple):
            keep, t_use, c_use = res
        else:
            keep, t_use, c_use = res, tri, rgb
        image = view(t_use[keep], c_use[keep], eye, center, span, (1200, 1200), cut)
        image.save(out_dir / f"{name}-{label}.png")
        x, y = (i % 2) * 600, (i // 2) * 630
        sheet.paste(image.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 15, y + 604), f"0{i + 1}    /    {name.upper()}    {label.upper()}", fill="#eef1f5", font_size=16)
    sheet_path = out_dir / f"{name}.png"
    sheet.save(sheet_path)
    return sheet_path
