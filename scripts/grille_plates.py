"""python -m scripts.grille_plates [--reload] — gate throat detail."""
import sys
from core.architecture import BuildRequest
from core.architecture.castle import Castle
from core.architecture.castleworks import checks
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from scripts.castle_plates import OUT, Image, ImageDraw, export_mesh_artifact, geometry, view
from scripts.drawbridge_plates import reload_parts


def gate(mode):
    c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=13))
    c.gate_tower(0, 0, 6.4, 6.5, 0, 11, 1.25, drawbridge=True, grille=mode)
    return c


def inspect(boxes, mode):
    lane = Bounds((-.85, 0, -.5), (.85, 2.1, .72))
    assert paved_below(lane, boxes.values())
    hits = [k for k, b in boxes.items() if lane.intersects(b)]
    assert len(hits) == (0 if mode == 'raised' else 7) and all('.portcullis.' in k for k in hits), hits
    sweep = Bounds((-1.35, 0, .54), (1.35, 6.07, .68))
    for k, b in boxes.items():
        if not any(r in k for r in ('.portcullis.', '.gate_chain.')):
            assert not sweep.intersects(b), k
    return len(hits)


def export(path, mode):
    c = gate(mode)
    assert all(ok for _, ok, *_ in checks(c.placements))
    inspect({p.id: Bounds.of(p) for p in c.placements}, mode)
    # Front elevation up to the chamber and first cross joist.
    c.placements[:] = [p for p in c.placements if -.61 < p.position[2] < .73 and
                       p.position[1] < 7 or p.role == 'bridge_bed' and abs(Bounds.of(p).high[1]) < .001
                       and p.position[2] > 0]
    export_mesh_artifact(compile_document(c.document({})).scene, path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (1200, 1320), '#23272a')
    for col, mode in enumerate(('raised', 'lowered')):
        path = OUT / f'grille-{mode}.glb'
        if '--reload' not in sys.argv:
            export(path, mode)
        parts = reload_parts(path)
        hits = inspect({k: Bounds(*m.bounds) for k, m in parts.items()}, mode)
        tri, rgb, boxes = geometry(path)
        print(mode, len(boxes), 'members', len(tri), 'faces', hits, 'lane intersections')
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-.48, .35, -1], [0, 3, 0], 12, None),
            ('interior', [.25, .15, 1], [0, 3.3, .6], 11, None),
            ('longitudinal section', [-1, 0, -.26], [0, 3.3, 1], 11, (0, -.02)),
        ]):
            im = view(tri, rgb, eye, center, span, (900, 615), cut)
            sheet.paste(im.resize((600, 410), Image.Resampling.LANCZOS), (600*col, 440*row))
            ImageDraw.Draw(sheet).text((600*col+12, 440*row+413), f'{mode} / {label}', font_size=18)
    sheet.save(OUT / 'grille.png')


if __name__ == '__main__':
    main()
