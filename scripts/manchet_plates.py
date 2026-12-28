"""OPENBLAS_NUM_THREADS=1 python -m scripts.manchet_plates [--reload]"""
from core.architecture.remount import faults as courser
from core.architecture.bakehouse import faults as manchet, intact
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
    path = OUT / 'manchet.glb'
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
    assert not list(courser(bounds))
    assert not (errors := list(manchet(bounds))), errors
    assert not list(chapel(bounds)) and not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, posterns, flour stores, ramp, galleries, oven soles and flues clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.82,.86,-1], [-18,3,-186], 81, None),
        ('interior', [-.25,.24,-1], [-29,.2,-176], 15, (2,-181)),
        ('section', [0,0,-1], [-18,4,-181], 37, (2,-181)),
        ('gallery', [-.38,.18,-1], [-7,7,-177], 19, (2,-184)),
        ('oven', [-1,.14,.31], [-30,1,-210], 16, (0,-30)),
        ('citadel', [-.98,.8,-.46], [-12,6,-82], 289, None),
    ]):
        mesh = tri
        im = view(mesh, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'manchet-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'MANCHET   /   SIEGE BAKERY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'manchet.png')


if __name__ == '__main__':
    main()
