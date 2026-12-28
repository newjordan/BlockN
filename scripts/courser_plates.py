"""OPENBLAS_NUM_THREADS=1 python -m scripts.courser_plates [--reload]"""
from core.architecture.remount import faults as courser, intact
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
    path = OUT / 'courser.glb'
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
    assert not (errors := list(courser(bounds))), errors
    assert not list(chapel(bounds)) and not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, stall lanes, posterns, subway and hay road clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.65,.78,-1], [-18,3,-131], 75, None),
        ('interior', [-.31,.22,-1], [-29,0,-138], 16, (2,-143)),
        ('section', [0,0,-1], [-18,4,-139], 43, (2,-139.5)),
        ('loft', [-.27,.22,-1], [-7,7,-137], 18, (2,-144)),
        ('manger', [-1,.23,-.34], [-25.5,-1,-135], 11, (0,-29)),
        ('citadel', [-.98,.8,-.46], [-9,7,-54], 230, None),
    ]):
        mesh = tri
        im = view(mesh, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'courser-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'COURSER   /   REMOUNT YARD    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'courser.png')


if __name__ == '__main__':
    main()
