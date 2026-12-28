"""OPENBLAS_NUM_THREADS=1 python -m scripts.solar_plates [--reload]"""
from core.architecture.solar import faults as solar, intact
from core.architecture.horse_gate import faults as spur
from core.architecture.siege_cistern import faults as cistern
from core.architecture.wardways import faults
from core.architecture.garrison import faults as chapel
from core.architecture.donjon import broken
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'solar.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        assert intact(doc.placements)
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not list(patrols(bounds))
    assert not list(approach(bounds))
    assert not list(faults(bounds))
    assert not list(cistern(bounds))
    assert not list(spur(bounds))
    assert not (errors := list(solar(bounds))), errors
    assert not list(chapel(bounds)) and not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, solar floors, roof connection, drops and flues clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    # Reverse the cut direction to look west into the hood and seat recesses.
    west = tri * [-1,1,1]
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.68,-.51], [0,9,-29], 194, None),
        ('interior', [-1,.19,-.29], [14,15.9,5], 21, (0,11)),
        ('section', [-1,0,0], [-16,12,5], 53, (0,-16.12)),
        ('roof', [-.8,.73,-1], [-6,23,5], 40, None),
        ('hearth', [-1,.27,-.34], [15,2.6,8], 10, (0,12)),
        ('privy', [-1,.21,-.22], [-16,11.7,5], 7, (0,-16.35)),
    ]):
        mesh = west if name in ("interior", "hearth") else tri
        im = view(mesh, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'solar-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'THE REEVE   /   WEST SOLAR    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'solar.png')


if __name__ == '__main__':
    main()
