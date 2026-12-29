"""OPENBLAS_NUM_THREADS=1 python -m scripts.havuz_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.havuz import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'havuz.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"havuz":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert not (errors := list(faults(boxes))), errors
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())),'clear samples')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    lo, hi = tri[:,:,0].min(1), tri[:,:,0].max(1)
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.65,.83,1], [44,19,-18], 205, None),
        ('docks', [.6,1,.35], [77,4,Z], 110, None),
        ('interior', [-.38,.22,1], [33,9,Z], 47, None),
        ('section', [0,.11,1], [70,5,Z+12], 87, None),
        ('frames', [.95,.22,.27], [78,3,Z+12], 45, None),
        ('aqueduct', [1,.28,.19], [79,8,Z], 89, None),
        ('caisson', [.8,.24,.47], [99,3,Z-12], 31, None),
        ('stairs', [.88,.84,.45], [56,0,Z-12], 26, None),
    ]):
        z = tri[:,:,2].mean(1)-Z
        keep = [slice(None),lo>=44.01,(lo>=22)&(hi<=44)&(z<0),
                (lo>=30)&(z<12)&(z>1),(lo>=61)&(hi<=96)&(z>6)&(z<17),
                (lo>=74)&(hi<=85),(lo>=95)&(z<0),(lo>=49)&(hi<=65)&(z<-7)][i]
        center[1] += 4.58
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'havuz-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   HAVUZ   /   ADMIRALTY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'havuz.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "havuz-preview.png")


if __name__ == '__main__':
    main()
