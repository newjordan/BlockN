"""OPENBLAS_NUM_THREADS=1 python -m scripts.multure_plates [--reload]"""
from core.architecture.remount import faults as courser
from core.architecture.bakehouse import faults as manchet
from core.architecture.chainhaven import faults as haven
from core.architecture.kran import faults as crane
from core.architecture.tallage import faults as lift
from core.architecture.schleuse import faults as lock
from core.architecture.multure import faults as grain, intact, lanes
from core.architecture.water_gate import faults as collar
from core.architecture.horse_gate import faults as spur
from core.architecture.siege_cistern import faults as cistern
from core.architecture.wardways import faults
from core.architecture.garrison import faults as chapel
from core.architecture.donjon import broken
from core.architecture import marstall as royal
from collections import Counter
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'marstall.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        assert intact(doc.placements) and Counter(royal.keys(doc.placements)) == royal.expected()
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not (errors := list(lock(bounds))), errors[:3]
    assert not (errors := list(grain(bounds))), errors[:3]
    assert not list(crane(bounds))
    assert not (errors := list(lift(bounds))), errors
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
    assert not (errors := list(royal.faults(bounds))), errors[:3]
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols and', len(list(royal.lanes())), 'stable lanes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mask = (tri[:,:,0].min(axis=1)>=119) & (tri[:,:,2].max(axis=1)<-169)
    local, paint = tri[mask], rgb[mask]
    assert not (errors := list(royal.road_faults(local))), errors[:3]
    print(6*royal.N, 'spiral rays clear')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.54,.54,-1], [172,7,-210], 124, None),
        ('interior', [-1,.15,.16], [202,15,-213], 25, (0,196)),
        ('section', [0,0,-1], [185,8,-205], 86, (2,-213.5)),
        ('spiral', [.53,.66,-1], [167,10,-205], 54, None),
        ('crossing', [.28,.38,-1], [135,-1,-205], 47, None),
        ('boxes', [-.33,.42,-1], [203,15,-212], 39, (2,-214)),
        ('drum', [-1,0,0], [167,10,-205], 69, (0,167)),
        ('citadel', [1,1,.16], [57,5,-48], 468, None),
    ]):
        if name == 'citadel':
            mesh, colors = tri, rgb
        else:
            mesh, colors = local, paint
        im = view(mesh, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'marstall-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'MARSTALL   /   ROYAL STABLES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'marstall.png')


if __name__ == '__main__':
    main()
