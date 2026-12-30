"""python -m scripts.gwozdziec_cupola_plates [--reload] · GLB-only proofs."""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import gwozdziec_cupola as g, projection
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'gwozdziec_cupola'
PATH = OUT / f'{NAME}.glb'
PALETTE = dict(ash='877363', slate='736863', smoke='79685c', silver='897e73',
               log='aa6f44', fir='cc915c', stud='734326', sash='562e21', pane='a2cdd1',
               fascia='612c1e', beam='a74f26', barge='733a23', belt='e3a03c', crest='6e4128',
               ridge='52392e', plate='a96735', queen='89422a', strut='ae6336',
               collar='9c4524', principal='803816', straining='bd703a', lath='945928',
               jack='b06339', rafter='ae6b35', hanger='db7c32', key='ffc333', ring='92392b',
               rib='c28f5f', yoke='3c777a', plank='ce8f56', board='daa16c', tread='ae6c3e',
               runner='603221', brace='8e4c2e', bench='8d4324', carved='b26230', cedar='7e3521',
               lake='a62128', coral='e94724', indigo='132b4a', azure='14578c', saffron='ffb527',
               leaf='71ad72', pine='095052', ivory='fff1c4')
PAPER = np.array([246, 237, 215])
INK = '#12263b'
SIZE = 1200


def reload():
    scene = trimesh.load_scene(PATH, process=False)
    parts = defaultdict(list)
    checked = set()
    for name in sorted(scene.graph.nodes_geometry, key=lambda k: int(k.split('.')[-1])):
        _, role, _ = name.split('.')
        transform, key = scene.graph[name]
        m = scene.geometry[key]
        if key not in checked:
            assert m.is_volume and m.body_count == 1 and m.area_faces.min() > 1e-10, name
            checked.add(key)
        assert bytes(m.visual.material.main_color[:3]).hex() == PALETTE[role]
        parts[role].append(trimesh.transform_points(m.vertices, transform)[m.faces])
    print(sum(map(len, parts.values())), 'solid members;',
          sum(len(t) for run in parts.values() for t in run), 'triangles', flush=True)
    return parts


def audit(parts):
    assert [len(parts[k]) for k in ('collar', 'hanger', 'key', 'ring', 'rib', 'yoke')] == [5, 12, 12, 8, 128, 32]
    joints, play, laps, saddles, bevels = defaultdict(list), [], [], [], []
    for n in range(8):
        mat = g.turn(-n)
        ring = [t @ mat for t in parts['ring']]
        laps.append(g.lap(ring[n], ring[(n+1)%8]))
        for i in range(4):
            yoke = parts['yoke'][i*8+n] @ mat
            saddles.append(g.saddle(yoke, np.concatenate(ring)))
            ray = [t @ mat for t in parts['rib'][32*i+n:32*(i+1):8]]
            ray.insert(2, yoke)
            bevels.extend(g.bevel(a, b, j) for j, (a, b) in enumerate(zip(ray, ray[1:]), 1))
        if n%2:
            continue
        for j, x in enumerate(g.STATIONS):
            origin = np.array([x, 0, g.R])
            z = (origin @ mat.T)[2]
            beam = parts['collar'][np.argmin(abs(g.BENTS-z))] @ mat-origin
            rod, key = (parts[k][4*j+n//2] @ mat-origin for k in ('hanger', 'key'))
            for name, pair in g.engagement(beam, rod, key, ring[n]-origin).items():
                joints[name].append(pair)
            play.append(g.backoff(rod, key, .04))
    report = [f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}']
    for name, fits in {**joints, 'folded laps': laps, 'saddles': saddles, 'bevels': bevels}.items():
        diff, area = np.array(fits).T
        report.append(f'{len(fits)} {name}: {abs(area).sum():.6f} m2, worst error {diff.max()*1e6:.4f} um')
        assert diff.max() < 2e-6 and abs(area).min() > .02, (name, diff, area)
    np.testing.assert_allclose(np.array(laps)[:, 1], [.0832, -.0832]*4, atol=1e-6)
    np.testing.assert_allclose(np.array(saddles)[:, 1], .034944, atol=1e-6)
    np.testing.assert_allclose(play, .0052, atol=1e-6)
    report.append(f'40 mm withdrawal: bed clearance {np.min(play)*1000:.5f} to {np.max(play)*1000:.5f} mm')
    text = '\n'.join(report)+'\n'
    print(text, end='', flush=True)
    (OUT/f'{NAME}-audit.txt').write_text(text)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(PALETTE)
    export(PATH, g.members)


SUN = trimesh.unitize([.28, .78, .68])


def faces(parts, sun=SUN):
    tri, rgb = [], []
    for role, stock in parts.items():
        if stock:
            t = np.concatenate(stock)
            n = trimesh.triangles.normals(t)[0]
            shade = .71+.51*np.maximum(0., n @ sun)+.09*n[:, 1]
            tri.append(t)
            rgb.append(shade[:, None]*list(bytes.fromhex(PALETTE[role])))
    return np.concatenate(tri), np.concatenate(rgb)


def label(sheet, x, y, text):
    ImageDraw.Draw(sheet).text((x, y), text, font_size=17, fill='#ffda86')


def image(rgb, ids):
    rgb[ids < 0] = PAPER
    return Image.fromarray(rgb.clip(0, 255).astype('uint8'))


def basis(eye):
    eye = trimesh.unitize(eye)
    right = trimesh.unitize(np.cross([0, 1, 0], eye))
    return np.column_stack((right, np.cross(right, eye), eye))


def surface(screen, w, h):
    visible = np.flatnonzero(g.vectors(screen)[:, 2] < 0)
    z, ids = projection.raster(screen[visible], w, h)
    hit = ids >= 0
    ids[hit] = visible[ids[hit]]
    return z, ids


def exterior(parts):
    t, colour = faces(parts)
    world = t-[1.27, 8.13, 1.37]
    n = 1728
    view = basis([.80, .308, 1])*(n/25.95)
    light = basis(SUN)*(n/34)
    mid = [n/2, n/2, 0]
    depth, ids = surface(world @ view+mid, n, n)
    atlas, _ = surface(world @ light+mid, n, n)
    y, x = np.nonzero(ids >= 0)
    u, v, d = ((np.column_stack((x, y, depth[y, x]))-mid) @ np.linalg.inv(view) @ light+mid).T
    lit = np.zeros_like(u)
    for i in (0, 1):
        for j in (0, 1):
            lit += .25*(atlas[v.astype(int)+i, u.astype(int)+j] < d+1.65)
    pixels = colour[ids]
    pixels[y, x] *= [.56, .64, .76]+lit[:, None]*[.58, .44, .28]
    return image(pixels, ids).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def interior(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    # Reflected ceiling in true plan, with the two steep registers shown
    # normal to their planes alongside it, so even the lowest roundels read upright.
    t, rgb = faces(parts, np.array([.16, -.88, -.43]))
    vault = (t[:, :, 1].min(axis=1) > 6.67) & (abs(t[:, :, ::2]).max(axis=(1, 2)) < 6.001)
    u = t[vault][:, :, [0, 2, 1]]*[1, -1, -1]
    _, ids = surface(u*62+[372, 372, 0], 744, 744)
    sheet.paste(image(rgb[vault][ids]*1.10, ids))
    label(sheet, 15, 751, 'REFLECTED CEILING    /    FOLDED TENT    +    FOUR SPANDRELS')
    # Align a detail view to a developed face of the lower canopy.
    for i, j in enumerate([10, 8]):
        (r, y), (s, h) = g.PROFILE[j:j+2]
        a = t[vault]
        near = (a[:, :, 2].min(axis=1) >= r-.001) & (a[:, :, 2].max(axis=1) <= s+.001)
        centre = [-.98 if not i else 0, (y+h)/2, (r+s)/2]
        screen = (a[near]-centre) @ basis([0, r-s, h-y])*(300 if not i else 438)+[226, 185, 0]
        _, ids = surface(screen, 452, 370)
        sheet.paste(image(rgb[vault][near][ids]*1.06, ids), (748, i*374))
    label(sheet, 763, 751, 'DETAILS    /    BIRD    +    FLOWERING BAND')
    # Open the west wall just inside the portal, looking east to the ark.
    a, src = projection._clip_near(t*[1, 1, -1], -5.69)
    depth, ids = projection.perspective(a*[1, 1, -1], [2.39, 2.70, 7.36], [.15, 3.76, -2.34],
                                        SIZE, 384, hfov=107, near=.8)
    fade = np.minimum(depth/92, .23)[..., None]
    sheet.paste(image(rgb[src[ids]]*(1-fade)*1.12+fade*PAPER, ids), (0, 780))
    label(sheet, 15, 1171, 'CUTAWAY    /    FROM THE WEST    +    OCTAGONAL BIMAH AND EASTERN ARK')
    return sheet


def cut(t, col, at, centre, span, w, h, *, only=False):
    t, src = projection._clip_near(t, at)
    screen = (t-centre)*[1, -1, -1]*(w/span)+[w/2, h/2, 0]
    # A cut tenon exits exactly where a mortise wall enters. Prefer the
    # exit on those coincident boundaries, irrespective of triangle order.
    nz = g.vectors(t)[:, 2]
    keep = abs(nz) > 1e-12
    src, screen, exit_face = src[keep], screen[keep], nz[keep] > 0
    screen[exit_face, :, 2] += 2e-6*w/span
    _, ids = projection.raster(screen, w, h)
    rgb = col[src[ids]]
    if only:
        ids[~exit_face[ids]] = -1
        rgb *= 1.3
    else:
        rgb[exit_face[ids]] = [18, 37, 55]
    return image(rgb, ids)


def section(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    t, c = faces(parts, np.array([.34, .46, -.81]))
    sheet.paste(cut(t, c, .013, [1.38, 9.22, 0], 30.5, SIZE, 772))
    label(sheet, 15, 781, 'TRANSVERSE    /    THROUGH BOTH HANGERS    +    DOUBLE ROOF ABOVE THE PAINTED VAULT')
    sheet.paste(cut(t @ g.turn(2), c, .013, [1.6, 10.24, 0], 20.1, SIZE, 355, only=True), (0, 809))
    label(sheet, 15, 1171, 'LONGITUDINAL    /    CROWN CLEARANCE    +    COLLAR LEVEL')
    return sheet


def detail(pieces, eye, centre, span, w, h):
    tri, rgb = faces(pieces)
    screen = (tri-centre) @ basis(eye)*(w/span)+[w/2, h/2, 0]
    _, ids = surface(screen, w, h)
    return image(rgb[ids]*1.13, ids)


def joinery(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    corner = dict(collar=parts['collar'][-1:], hanger=[parts['hanger'][4]],
                  key=[parts['key'][4]], ring=[parts['ring'][0]])
    # Two central yokes, taken off. Crop the collar and ring at the next rod.
    offsets = dict(collar=[0, 0, 0], hanger=[0, .56, 0], key=[.51, 0, .62], ring=[0, 0, 0])
    free = {}
    for role, (t,) in corner.items():
        for s in (-1, 1):
            t, _ = projection._clip_near(t[:, :, [2, 1, 0]]*[1, 1, s], -.718)
            t = t[:, :, [2, 1, 0]]*[s, 1, 1]
        free[role] = [t+offsets[role]]
    free['yoke'] = [parts['yoke'][i]+[s*.23, .42, 0] for i, s in [(8, -1), (16, 1)]]
    sheet.paste(detail(free, [.57, .48, 1], [0, 11.38, g.R], 2.56, 616, 1124))
    label(sheet, 15, 1138, 'HEADED ROD    /    LIFTED THROUGH COLLAR')
    label(sheet, 15, 1168, 'TWO SADDLES    +    WITHDRAWN KEY')
    t, c = faces(corner)
    for top, y, title in [(0, 12.48, 'HEAD    /    TWO 130 mm SHOULDERS'),
                          (386, 9.696, 'TUSK    /    LEVEL WINGS + RAKED BED')]:
        sheet.paste(cut(t, c, g.R+.005, [0, y, 0], .868, 580, 346, only=True), (620, top))
        label(sheet, 635, top+354, title)
    # Show both folds of a real table lap, not a stock mitre specimen.
    p = [g.K*g.R, g.TABLE, g.R]
    joint = [t-p for t in parts['ring'][:2]]
    sheet.paste(detail({'ring': [joint[0]], 'hanger': [joint[1]+[0, .324, 0]]},
                       [.12, .64, 1], [0, .135, 0], 1.46, 580, 388), (620, 772))
    label(sheet, 635, 1169, 'TABLE LAP    /    DIAGONAL LIFTED')
    return sheet


def main():
    if '--reload' not in sys.argv:
        build()
    parts = reload()
    audit(parts)
    sheet = Image.new('RGB', (1200, 1260), INK)
    for i, render in enumerate((exterior, interior, section, joinery)):
        plate = render(parts)
        tag = render.__name__
        plate.save(OUT/f'{NAME}-{tag}.png')
        x, y = 600*(i%2), 630*(i//2)
        sheet.paste(plate.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        label(sheet, x+16, y+605, f'0{i+1}    /    GWOZDZIEC    +    1731     /     {tag.upper()}')
        print(tag, plate.size, flush=True)
    sheet.save(OUT/f'{NAME}.png')


if __name__ == '__main__':
    main()
