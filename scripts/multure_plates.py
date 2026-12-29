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
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'multure.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        assert intact(doc.placements)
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
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols and', len(list(lanes())), 'grain routes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    mask = (tri[:,:,0].min(axis=1)>=33) & (tri[:,:,2].max(axis=1)<-169)
    local, paint = tri[mask], rgb[mask]
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.64,.64,-1], [78,0,-205], 133, None),
        ('interior', [-1,.19,.15], [109,6,-205], 27, (0,99)),
        ('section', [-1,0,0], [107,7,-205], 78, (0,106.8)),
        ('reserve', [1,.82,-.43], [107,4,-226], 46, None),
        ('crossing', [.28,.38,-1], [49,-3,-205], 50, None),
        ('sweep', [-.3,.42,-1], [107,1,-204], 18, (2,-208)),
        ('cart', [0,0,-1], [77,1,-205], 98, (2,-205)),
        ('citadel', [1,1,.16], [25,5,-24], 460, None),
    ]):
        if name == 'citadel':
            mesh, colors = tri, rgb
        else:
            mesh, colors = local, paint
        im = view(mesh, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'multure-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'MULTURE   /   SIEGE GRANARY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'multure.png')


if __name__ == '__main__':
    main()
