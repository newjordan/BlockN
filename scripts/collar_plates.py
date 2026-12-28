"""OPENBLAS_NUM_THREADS=1 python -m scripts.collar_plates [--reload]"""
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
    path = OUT / 'collar.glb'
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
    assert not (errors := list(collar(bounds))), errors[:4]
    assert not list(chapel(bounds)) and not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, both boat tunnels, quay, guardrooms and patrol stairs clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.4,.55,1], [0,7,2], 139, None),
        ('interior', [-.09,.12,-1], [0,2,43], 17, (2,39)),
        ('section', [-1,.08,0], [3,3,39], 34, (0,3)),
        ('quay', [-.42,.58,-1], [0,3,37], 44, (2,26)),
        ('watch', [-1,.05,.02], [10,6,42], 28, (0,10)),
        ('boom', [.08,.09,1], [0,3,50], 32, None),
    ]):
        keep = tri[:,:,2].max(axis=1)>25 if i else slice(None)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'collar-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'THE COLLAR  |  WATER GATE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'collar.png')


if __name__ == '__main__':
    main()
