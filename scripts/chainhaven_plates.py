"""OPENBLAS_NUM_THREADS=1 python -m scripts.chainhaven_plates [--reload]"""
from core.architecture.remount import faults as courser
from core.architecture.bakehouse import faults as manchet
from core.architecture.chainhaven import faults as haven, intact
from core.architecture.water_gate import faults as collar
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
    path = OUT / 'chainhaven.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        assert intact(doc.placements)
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not list(collar(bounds))
    assert not (errors := list(haven(bounds))), errors
    assert not list(patrols(bounds))
    assert not list(approach(bounds))
    assert not list(faults(bounds))
    assert not list(cistern(bounds))
    assert not list(spur(bounds))
    assert not list(courser(bounds))
    assert not (errors := list(manchet(bounds))), errors
    assert not list(chapel(bounds)) and not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, lock, quay stairs, chain chambers, weight travel and dock shelters clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.68,.68,1], [0,6,64], 77, None),
        ('interior', [-1,.25,.42], [12,6,71], 20, (0,9)),
        ('section', [0,0,-1], [0,8,71], 45, (2,70.65)),
        ('quay', [-1,.58,.38], [15,4,52], 34, (0,11)),
        ('sheave', [.05,.12,-1], [10,4,71], 9, (2,70)),
        ('citadel', [.84,.86,1], [0,5,-57], 336, None),
    ]):
        mesh = tri
        im = view(mesh, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'chainhaven-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'CHAINHAVEN   /   TIDAL FOREBASIN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'chainhaven.png')


if __name__ == '__main__':
    main()
