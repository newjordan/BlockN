"""OPENBLAS_NUM_THREADS=1 python -m scripts.cark_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cark import faults
from core.architecture.kagit import faults as mill_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'cark.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"cark":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))+list(mill_faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces; mill, three drops, inspection stairs and aqueduct clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.48,.46,-1], [77,17,-17], 235, None),
        ('viaduct', [.32,.24,-1], [143,10,-23.4], 95, None),
        ('interior', [-.3,.23,-1], [50,6,-23.4], 28, (2,-32)),
        ('section', [.03,.04,-1], [128,10,-23.4], 48, (2,-23.75)),
        ('stairs', [-.45,.78,-1], [122,10,-23.4], 65, None),
        ('wheel', [.15,.19,-1], [131,13,-23.4], 10, (2,-24.1)),
    ]):
        keep = slice(None) if not i else tri[:,:,0].min(axis=1)>88
        if name == 'interior':
            keep = (tri[:,:,0].min(axis=1)>=40.49) & (tri[:,:,0].max(axis=1)<=60.51)
            keep &= (tri[:,:,1].max(axis=1)<=12.01) & (tri[:,:,2].max(axis=1)<=-12.89)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'cark-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   CARK   /   THREE HEADS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'cark.png')


if __name__ == '__main__':
    main()
