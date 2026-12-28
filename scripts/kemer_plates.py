"""OPENBLAS_NUM_THREADS=1 python -m scripts.kemer_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.kemer import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kemer.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"kemer":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; court, both roads, water, walks, stairs and ten floodways clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.68,.45,-1], [61,19,-15], 212, None),
        ('river', [-.27,.17,-1], [92,5,-23.4], 146, None),
        ('interior', [-.32,.16,-1], [92,15,-23.4], 60, (2,-30)),
        ('section', [-1,.04,.01], [92,9,-23.4], 76, (0,92)),
        ('stairs', [-.55,.65,-1], [72,5,-23.4], 37, None),
        ('lantern', [.5,.33,-1], [92,21,-23.4], 42, None),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>21
        if name == 'stairs':
            keep &= abs(tri[:,:,2].mean(axis=1)+23.4)<8
        if name == 'interior':
            keep &= abs(tri[:,:,0].mean(axis=1)-92)<10
        center[1] += 14
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kemer-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   KEMER   /   TEN WATERS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kemer.png')


if __name__ == '__main__':
    main()
