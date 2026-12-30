"""python -m scripts.airai_bai_plates [--reload] · CPU plates from GLB only."""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import airai_bai as bai, projection
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'airai_bai'
PATH = OUT / f'{NAME}.glb'
PALETTE = dict(post='86321d', rafter='a84624', tie='853429', collar='bd5a27', strut='6e3824',
               runner='4a2822', joist='a25732', plank='df9755', board='cf8546', step='c76a35',
               jamb='ac4623', rail='7e2b17', wall='f0ae46', gable='ffb529', coal='211b1b',
               lime='ffefd2', gold='ffbd31', red='cb2617', fibre='ffe097', coir='e7972e',
               leaf='b27038', straw='d29a58', palm='bc8146', reed='c68e4e', lath='694023', ridge='854523')
INK = '#162e33'
PAPER = [244, 235, 208]
SIZE = 1200


def reload():
    scene = trimesh.load_scene(PATH, process=False)
    checked, parts = set(), defaultdict(list)
    for name in sorted(scene.graph.nodes_geometry, key=lambda n: int(n.rsplit('.', 1)[1])):
        transform, key = scene.graph[name]
        mesh = scene.geometry[key]
        _, role, _ = name.split('.')
        if key not in checked:
            assert mesh.is_volume and mesh.body_count == 1 and mesh.area_faces.min() > 1e-10, name
            checked.add(key)
        assert bytes(mesh.visual.material.main_color[:3]).hex() == PALETTE[role]
        parts[role].append(trimesh.transform_points(mesh.vertices, transform)[mesh.faces])
    print(sum(map(len, parts.values())), 'solid members;',
          sum(len(t) for pieces in parts.values() for t in pieces), 'triangles', flush=True)
    return parts


def audit(parts):
    """Recover each joint in its local frame after export, including both slopes."""
    assert [len(parts[r]) for r in ('tie', 'post', 'rafter', 'coir', 'fibre', 'gable')] == [11, 22, 22, 44, 44, 40]
    fits, wraps, steps, rakes = [], [], [], []
    for i, z in enumerate(bai.BENTS):
        for j, sign in enumerate([1, -1]):
            def local(t):
                return (t-[0, 0, z])*[sign, 1, sign]
            k = i*2+j
            beam, leg = local(parts['tie'][i]), local(parts['rafter'][k])
            fits.append(bai.bearing(beam, local(parts['post'][k]), leg))
            eye = bai.throat(beam, leg)
            belts = [local(parts[r][m]) for m in (2*k, 2*k+1) for r in ('fibre', 'coir')]
            assert bai.separation(belts) > .00299
            wraps.extend(bai.binding(eye, t) for t in belts)
            if z*sign == 10:
                boards = [local(t) for t in parts['gable'][j::2]]
                for n, (lower, upper) in enumerate(zip(boards, boards[1:]), 1):
                    steps.append(bai.lap(lower, upper, bai.BED+n*bai.COURSE))
                p = bai.points(np.concatenate(boards))
                for side in [1, -1]:
                    r = leg if side == 1 else local(parts['rafter'][k ^ 1])
                    q = bai.points(r)
                    # Recover the actual slope from the lowest ridge and inner heel.
                    a = q[abs(q[:, 0]) < .01, 1].min()
                    h = q[abs(side*q[:, 0]-2.60) < .01]
                    pitch = (a-h[:, 1].min())/abs(h[0, 0])
                    end = p[side*p[:, 0] >= -1e-6]
                    rakes.append(abs(a-end[:, 1]-pitch*abs(end[:, 0])).max())
    loads = np.array([areas for _, areas in fits])
    error = max(e for e, _ in fits)
    np.testing.assert_allclose(loads, np.tile([.0896, .0896, .0392, .0392], (22, 1)), atol=3e-7)
    face, clear, turn = np.array(wraps).T
    assert max(error, face.max(), *rakes) < 2e-6 and clear.min() > .00349
    assert np.allclose(turn, 1)
    mismatch, drop, contact = np.array(steps).T
    assert mismatch.max() < 2e-6 and np.allclose(drop, .072) and contact.min() > .0187
    # Exclude the ridge caps, which also use straw. Group by measured head
    # location, not by instancing order or by the colour of the sheaf.
    tiles = np.array([t for role in set(bai.PALM) for t in parts[role] if len(t) == 12])
    assert len(tiles) == 11520
    laps = []
    for s in [-1, 1]:
        slope = tiles[s*tiles[..., 0].mean(axis=(1, 2)) > 0]*[s, 1, s]
        idx = slope[..., 0].min(axis=(1, 2)).argsort()
        laps.append(bai.thatch_laps(slope[idx].reshape(40, 144, 12, 3, 3)))
    seam, level, cover, area = np.array(laps).T
    assert max(seam.max(), level.max()) < 2e-6 and cover.min() > .058
    report = (f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}\n'
              f'{len(fits)} post sockets / heel landings, {loads[:, 0].sum():.6f} / {loads[:, 2].sum():.6f} m2; '
              f'maximum vertex mismatch {error*1e6:.4f} um\n'
              f'{len(wraps)} closed coir turns, winding {turn.min():.5f} to {turn.max():.5f}; '
              f'worst eight-flat error {face.max()*1e6:.4f} um; least bore side margin {clear.min()*1e3:.5f} mm\n'
              f'{len(steps)} shiplaps, {contact.sum():.6f} m2 buried contact; minimum drop {drop.min()*1e3:.4f} mm; '
              f'worst seam / rake error {mismatch.max()*1e6:.4f} / {max(rakes)*1e6:.4f} um\n'
              f'{len(tiles)} folded bundles; {area.sum():.6f} m2 plan overlap; minimum horizontal cover '
              f'{cover.min()*1e3:.4f} mm; max seam / vertical spread {seam.max()*1e6:.4f} / {level.max()*1e6:.4f} um\n')
    (OUT/f'{NAME}-audit.txt').write_text(report)
    print(report, end='', flush=True)


SUN = np.array([.48, .62, .62])


def faces(parts):
    tri, colour = [], []
    for role, stock in parts.items():
        if not stock:
            continue
        t = np.concatenate(stock)
        normal = trimesh.triangles.normals(t)[0]
        shade = .64+.12*normal[:, 1]+.53*np.maximum(0., normal @ SUN)
        tri.append(t)
        colour.append(shade[:, None]*list(bytes.fromhex(PALETTE[role])))
    return np.concatenate(tri), np.concatenate(colour)


def image(rgb, ids):
    rgb[ids < 0] = PAPER
    return Image.fromarray(rgb.clip(0, 255).astype('uint8'))


def label(sheet, x, y, text):
    ImageDraw.Draw(sheet).text((x, y), text, font_size=17, fill='#ffe099')


def basis(eye, scale):
    eye = trimesh.unitize(eye)
    right = trimesh.unitize(np.cross([0, 1, 0], eye))
    return np.column_stack((right, np.cross(right, eye), eye))*scale


def surfaces(screen, w, h):
    a, b = screen[:, 1]-screen[:, 0], screen[:, 2]-screen[:, 0]
    visible = np.flatnonzero(a[:, 0]*b[:, 1] < a[:, 1]*b[:, 0])
    depth, ids = projection.raster(screen[visible], w, h)
    hit = ids >= 0
    ids[hit] = visible[ids[hit]]
    return depth, ids


def exterior(parts):
    tri, col = faces(parts)
    size = 1800
    view = basis([.515, .19, 1], size/17.7)
    light = basis(SUN, size/27)
    mid = np.array([size/2, size/2, 0])
    world = tri-[0, 5.88, 0]
    depth, ids = surfaces(world @ view+mid, size, size)
    atlas, _ = surfaces(world @ light+mid, size, size)
    y, x = np.nonzero(ids >= 0)
    u, v, d = ((np.column_stack((x, y, depth[y, x]))-mid) @ np.linalg.inv(view) @ light+mid).T
    lit = np.zeros_like(d)
    for i in range(2):
        for j in range(2):
            lit += .25*(atlas[v.astype(int)+i, u.astype(int)+j] < d+1.85)
    rgb = col[ids]
    rgb[y, x] *= [.62, .68, .78]+lit[:, None]*[.47, .39, .26]
    return image(rgb, ids).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def interior(parts):
    tri, rgb = faces(parts)
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    # Take away the front gable bent, retaining the next ten.
    t, src = projection._clip_near(tri*[1, 1, -1], -9.5)
    for y, h, eye, target, angle, title in [
            (0, 678, [.22, 1.49, 10.5], [-.2, 2.16, 0], 78, 'COUNCIL FLOOR    /    RECESSED TIE CARVINGS'),
            (716, 446, [-.45, 3.63, 10.4], [.23, 7.36, 3], 81, 'LOOKING UP    /    TWO LEVELS OF COLLARS')]:
        depth, ids = projection.perspective(t*[1, 1, -1], eye, target, SIZE, h, hfov=angle)
        fog = np.minimum(.46, depth[..., None]/50)
        pixels = rgb[src[ids]]*(1-fog)*[1.21, 1.23, 1.24]+fog*PAPER
        sheet.paste(image(pixels, ids), (0, y))
        label(sheet, 18, y+h+8, title)
    return sheet


def section(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    t, c = faces(parts)
    w, h = 598, 905
    # True front elevation alongside the same scale cut at the centre bent.
    front = (t-[0, 6.07, 0])*[1, -1, 1]*(h/12.94)+[w/2, h/2, 0]
    _, ids = surfaces(front, w, h)
    sheet.paste(image(c[ids]*1.08, ids))
    label(sheet, 16, h+7, '01    /    PAINTED GABLE     +     20 STRAKES')
    sheet.paste(cut(t, c, 0, [0, 6.07, 0], w*12.94/h, w, h, slice_only=True), (602, 0))
    label(sheet, 620, h+7, '02    /    CROSS CUT     +     MID-HALL')
    along = t[:, :, [2, 1, 0]]*[-1, 1, 1]
    sheet.paste(cut(along, c, .01, [0, 2.22, 0], 23.6, SIZE, 221), (0, 943))
    label(sheet, 18, 1171, '03    /    LONGITUDINAL CUT    +    LOWER REGISTER     /    TEN 2 m BAYS')
    return sheet


def cut(t, col, at, centre, span, w, h, slice_only=False):
    # Clip at a real plane; a first exit face means the plane crossed stock.
    t, src = projection._clip_near(t, at)
    screen = (t-centre)*[1, -1, -1]*(w/span)+[w/2, h/2, 0]
    with np.errstate(invalid='ignore'):
        _, ids = projection.raster(screen, w, h)
    exit_face = bai.area_vectors(t)[:, 2] > 0
    rgb = col[src[ids]]
    if slice_only:
        ids[~exit_face[ids]] = -1
        rgb *= 1.15
    else:
        rgb[exit_face[ids]] = [17, 61, 63]
    return image(rgb, ids)


def joinery(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    corner = {r: [t for t in parts[r] if abs(t[..., 2]).min() < .17 and t[..., 0].max() > 2.3]
              for r in ('post', 'tie', 'rafter', 'fibre', 'coir')}
    # Draw the binding forward intact, lift the birdsmouth and drop the tenon.
    offsets = dict(post=[0, -.19, 0], tie=[0, 0, 0], rafter=[0, .33, 0],
                   coir=[0, 0, .57], fibre=[0, 0, .57])
    pieces = {r: [t+offsets[r] for t in run] for r, run in corner.items()}
    tri, rgb = faces(pieces)
    # Cut stock back to keep the exposed socket and both bevels legible.
    tri, src = projection._clip_near(tri[:, :, [2, 1, 0]], 1.78)
    tri = tri[:, :, [2, 1, 0]]
    view = basis([.81, .49, 1], SIZE/2.30)
    screen = (tri-[2.45, 3.12, .19]) @ view+[600, 366, 0]
    _, ids = projection.raster(screen, SIZE, 724)
    sheet.paste(image(rgb[src[ids]]*1.14, ids))
    label(sheet, 18, 733, 'HEEL EXPLODED    /    BLIND SOCKET      +      BIRDSMOUTH      +      FOUR CLOSED COIR TURNS')
    # Distinguish contacting stocks by end-grain colour in both slices.
    t = np.concatenate([piece for run in corner.values() for piece in run])
    inks = dict(post='c76831', tie='6b301f', rafter='15595b', fibre='ffad13', coir='ffb900')
    c = np.concatenate([np.tile(list(bytes.fromhex(inks[role])), (len(piece), 1))
                        for role, run in corner.items() for piece in run]).astype(float)
    sheet.paste(cut(t, c, .001, [2.52, 2.99, 0], 1.08, 598, 400, True), (0, 763))
    label(sheet, 18, 1171, 'SEATED    /    120 mm TENON')
    # The second turn centres on X = 2.6505. Look through the actual bore.
    t = t[:, :, [2, 1, 0]]*[-1, 1, 1]
    sheet.paste(cut(t, c, 2.6505, [0, bai.BED, 0], .64, 598, 400, True), (602, 763))
    label(sheet, 620, 1171, 'ACROSS TURN 02    /    FOUR 30 mm BEVELS')
    return sheet


def main():
    if '--reload' not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        COLORS.update(PALETTE)
        export(PATH, bai.members)
    parts = reload()
    audit(parts)
    sheet = Image.new('RGB', (1200, 1260), INK)
    for i, render in enumerate((exterior, interior, section, joinery)):
        plate = render(parts)
        name = render.__name__
        plate.save(OUT/f'{NAME}-{name}.png')
        x, y = 600*(i%2), 630*(i//2)
        sheet.paste(plate.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        label(sheet, x+18, y+605, f'0{i+1}    /    AIRAI BAI     +     PALAU     /     {name.upper()}')
        print(name, plate.size, flush=True)
    sheet.save(OUT/f'{NAME}.png')


if __name__ == '__main__':
    main()
