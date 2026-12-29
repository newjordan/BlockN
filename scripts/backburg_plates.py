"""OPENBLAS_NUM_THREADS=1 python -m scripts.backburg_plates [--reload]"""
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
from core.architecture import backburg as bakery
from collections import Counter
from pathlib import Path
import sys

from scripts.stone_instances import export_instances
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'backburg.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        assert intact(doc.placements) and Counter(royal.keys(doc.placements)) == royal.expected()
        assert Counter(bakery.keys(doc.placements)) == bakery.expected()
        export_instances(doc, path)
        del doc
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
    assert not (errors := list(bakery.faults(bounds))), errors[:3]
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(bakery.lanes())), 'lanes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mask = (tri[:,:,0].min(axis=1)>=224.999) & (tri[:,:,0].max(axis=1)>225.001)
    local, paint = tri[mask], rgb[mask]
    assert not (errors := list(bakery.ray_faults(local))), errors[:3]
    print('320 tread, 48 hearth and 48 bore rays clear')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.6,.52,-1], [265,7,-213], 100, None),
        ('interior', [-1,.18,-.25], [253,5,-213.5], 25, (0,247)),
        ('section', [0,0,-1], [262,8,-208], 51, (2,-208)),
        ('spiral', [1,.63,-.55], [295,9,-203], 54, None),
        ('gallery', [-.7,.29,-1], [260,6,-224], 34, None),
        ('hearth', [-1,0,0], [249,9,-213.5], 25, (0,249)),
        ('flues', [.17,.95,-1], [261,14,-213], 55, None),
        ('citadel', [.22,1,-1], [105,5,-49], 546, None),
    ]):
        if name == 'citadel':
            mesh, colors = tri, rgb
        else:
            mesh, colors = local, paint
        im = view(mesh, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'backburg-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BACKBURG   /   SIEGE BAKERY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'backburg.png')


if __name__ == '__main__':
    main()
