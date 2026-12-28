"""OPENBLAS_NUM_THREADS=1 python -m scripts.aureole_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.aureole import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'aureole.glb'
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'treasury':True})
    from core.architecture.cathedral import Cathedral
    z = Cathedral(request).cross
    expected = None
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes,z))
    assert not errors, errors[:8]+errors[-4:]
    print(path, len(boxes), 'members', len(tri), 'faces; transept, 50 rises, balconies, dogleg and patrol clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.61,-1], [16,19,1], 114, None),
        ('gallery', [-.56,.32,-1], [37,7,z], 52, None),
        ('interior', [-1,.08,-.19], [31,8,z], 30, (0,21)),
        ('section', [0,0,-1], [38,7,z], 43, (2,z+.1)),
        ('relics', [-.36,.1,-1], [35,5,z+4], 15, (2,z)),
        ('strongroom', [.08,1,-.45], [50,1,z], 26, None),
    ]):
        mid = tri.mean(1)
        keep = slice(None) if i==0 else mid[:,0]>16.4
        if name=='strongroom':
            keep &= (tri[:,:,1].max(1)<3) & (mid[:,0]>42)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'aureole-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   AUREOLE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'aureole.png')


if __name__ == '__main__':
    main()
