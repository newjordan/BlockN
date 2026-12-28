"""OPENBLAS_NUM_THREADS=1 python -m scripts.kiln_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.imperial_baths import clear, service_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kiln.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"kiln":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert service_clear(boxes) and clear(-35, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; stair, firing aisles, three eyes, hot slab bypasses and six flues clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ("exterior", [-1,.56,-.72], [-9,25,0], 123, None),
        ("interior", [.08,.12,-1], [-35,3,-24], 19, (2,-25)),
        ("section", [-1,.09,.04], [-35,7,3], 62, (0,-34)),
        ("stair", [.05,.16,-1], [-29,3,-23.4], 22, (2,-23.7)),
    ]):
        im = view(tri * [1,1,-1] if name == "interior" else tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kiln-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   STOKEHOUSE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kiln.png')


if __name__ == '__main__':
    main()
