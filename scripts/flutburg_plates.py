"""OPENBLAS_NUM_THREADS=1 python -m scripts.flutburg_plates [--reload]"""
from core.architecture.remount import faults as courser
from core.architecture.bakehouse import faults as manchet
from core.architecture.chainhaven import faults as haven
from core.architecture.kran import faults as crane
from core.architecture.tallage import faults as lift
from core.architecture.schleuse import faults as lock
from core.architecture.multure import faults as grain, intact
from core.architecture.water_gate import faults as collar
from core.architecture.horse_gate import faults as spur
from core.architecture.siege_cistern import faults as cistern
from core.architecture.wardways import faults
from core.architecture.garrison import faults as chapel
from core.architecture.donjon import broken
from core.architecture import marstall as royal
from core.architecture import backburg as bakery
from core.architecture import felsenwerk
from core.architecture import flutburg as fort
from collections import Counter
from pathlib import Path
import sys

from scripts.stone_instances import export_instances
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'flutburg.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        assert intact(doc.placements) and Counter(royal.keys(doc.placements)) == royal.expected()
        assert Counter(bakery.keys(doc.placements)) == bakery.expected()
        assert len(set(fort.keys(doc.placements))) == 624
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
    assert not list(felsenwerk.faults(bounds))
    assert not (errors := list(fort.faults(bounds))), errors[:3]
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(fort.lanes())), 'lanes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mask = tri[:,:,0].mean(axis=1)>366.00001
    local, paint = tri[mask], rgb[mask]
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.65,.5,1], [402,5,-214], 94, None),
        ('interior', [-1,.12,.23], [408,11,-213.5], 21, (0,404)),
        ('section', [0,0,-1], [402,4,-214], 78, (2,-213.5)),
        ('hoist', [-.55,.15,-1], [407,11,-213.5], 14, (2,-216.5)),
        ('spillway', [.28,.22,-1], [396,-4,-219], 27, None),
        ('stairs', [0,.15,-1], [408,9,-220.5], 19, (2,-221.3)),
        ('approach', [-1,.19,.24], [379,7,-213.5], 51, None),
        ('citadel', [.22,1,-1], [177,5,-55], 667, None),
    ]):
        if name == 'citadel':
            mesh, colors = tri, rgb
        else:
            mesh, colors = local, paint
        im = view(mesh, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'flutburg-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'FLUTBURG   /   FLOOD BARBICAN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'flutburg.png')


if __name__ == '__main__':
    main()
