"""OPENBLAS_NUM_THREADS=1 python -m scripts.parousia_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.parousia import faults, route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'parousia.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', variant='rayonnant', detail='concept', parameters={'parousia':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(tri,-26.752))
    assert not errors, [(round(float(x),2),round(float(z+26.752),2),round(float(y),2)) for x,z,y,_ in errors]
    print(path, len(boxes), 'members', len(tri), 'faces; ',len(list(route(-26.752))),'route samples clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.63,.38,-1], [0,19,-5], 106, None),
        ('screen', [.13,.13,-1], [0,6,-36], 26, None),
        ('interior', [.23,.09,1], [0,9,-24], 22, None),
        ('section', [-1,.04,0], [0,12,-26], 42, (0,0)),
        ('lattice', [.28,.14,-1], [8,42,-24], 25, None),
        ('judgement', [-.32,.12,-1], [0,6.6,-36], 9, None),
    ]):
        keep = slice(None) if i==0 else tri[:,:,2].mean(1)<-14
        if i in (1,5):
            keep &= tri[:,:,2].mean(1)<-31
        if i==2:
            keep &= (tri[:,:,2].mean(1)<-20)&(abs(tri[:,:,0].mean(1))<5.4)
        if i==4:
            keep &= (tri[:,:,0].mean(1)>4)&(tri[:,:,1].mean(1)>31)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'parousia-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   PAROUSIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'parousia.png')


if __name__ == '__main__':
    main()
