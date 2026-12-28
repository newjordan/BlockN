"""OPENBLAS_NUM_THREADS=1 python -m scripts.spur_plates [--reload]"""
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
    path = OUT / 'spur.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not list(patrols(bounds))
    assert not list(approach(bounds))
    assert not list(faults(bounds))
    assert not list(cistern(bounds))
    assert not list(spur(bounds))
    assert not list(chapel(bounds)) and not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, drawspan, counterweight pit and twin mounted sorties clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ("exterior", [-.42,.68,-1], [-6,6,-38], 189, None),
        ("interior", [-.13,.15,-1], [-18,1,-110], 23, (2,-113)),
        ("section", [-1,0,0], [-18,1,-102], 42, (0,-18)),
        ("sortie", [-.56,.38,-1], [-18,1,-112], 35, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'spur-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'THE SPUR  |  CAVALRY GATES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'spur.png')


if __name__ == '__main__':
    main()
