"""OPENBLAS_NUM_THREADS=1 python -m scripts.buzluk_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.buzluk import faults, route, Z
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'buzluk.glb'
    expected = None
    request = BuildRequest(product="ottoman-mosque", variant="imperial", width=42, height=60, depth=72, bays=20, detail="concept", parameters={"buzluk":True})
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
        ('exterior', [.62,.76,1], [52,20,-13], 206, None),
        ('crown', [.45,1,-.8], [80,20,Z], 46, None),
        ('interior', [-1,.42,.48], [80,16,Z], 54, (0,80)),
        ('section', [-1,.02,0], [80,15,Z], 53, (0,80)),
        ('well', [-1,.37,.22], [80,7.5,Z+6.5], 28, (0,80)),
        ('snow', [.65,.74,.85], [118,3,Z], 58, None),
        ('aqueduct', [.34,.44,1], [45,8,Z], 58, None),
        ('descent', [0,.14,1], [80,12,Z], 134, (2,Z)),
    ]):
        z = tri[:,:,2].mean(1)-Z
        y = tri[:,:,1].mean(1)
        drum = (lo>65.5)&(hi<94.5)
        keep = [slice(None),drum,drum,drum,drum&(z>1)&(z<12)&(y<15)&((tri[:,:,0].mean(1)-80)**2+(z-6.5)**2<30),
                (lo>=94)&(y<8.2),(lo>21)&(hi<=66)&(y<18.6)&((hi<65.6)|(y<10.1)),lo>21][i]
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'buzluk-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'IMPERIAL   /   BUZLUK   /   ICE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'buzluk.png')
    sheet.resize((700,980), Image.Resampling.LANCZOS).save(OUT / "buzluk-preview.png")


if __name__ == '__main__':
    main()
