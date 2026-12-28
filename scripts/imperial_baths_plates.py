"""OPENBLAS_NUM_THREADS=1 python -m scripts.baths_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.imperial_baths import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'baths.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"hammam":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(-35, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; three eyes, hot slab bypasses and six flues clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ("exterior", [-1,.56,-.72], [-9,22,0], 111, None),
        ("interior", [.08,.12,-1], [-35,8,14], 21, (2,11)),
        ("section", [-1,.09,.04], [-35,8,0], 47, (0,-35)),
        ("hypocaust", [.1,.23,-1], [-35,3,1], 17, (2,-1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'baths-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   HAMMAM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'baths.png')


if __name__ == '__main__':
    main()
