"""python -m scripts.canandaigua_elm_plates [--reload]"""
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw

from core.architecture import canandaigua_elm as elm, projection
from .castle_plates import view
from .tenshukaku_plates import COLORS, OUT, export, reload


NAME = 'canandaigua_elm'
SIZE = 1200
PAPER = (236, 231, 217)
INK = '#203137'
PALETTE = dict(
    meadow='ae9f64', pale='89472d', pole='b1643a', bark='754333', rail='c28145',
    west='bd632e', east='de9452', turn='f5ce87', under='9e3421', over='ffcf53',
    sling='ffd172', splice='ffcc68', girt='833623', batten='cc8042', hoop='503426',
    clamp='71412c', verge='523125', elm='ae744d', grey='94735a', russet='9d5433',
    ash='b88e68', ochre='cb884a', rim='6b3423', shutter='87422d', prop='daa161',
    jamb='ce8240', standard='9b512b', lintel='582d1d', picket='482f24',
    post='bb6832', ledger='733122', joist='a0542c', plank='cf904e', reed='e7b967',
    straw='ffe7ae', madder='a13022', splint='de8d39', dryer='813921',
    maize='ffc539', flint='c83a1d', husk='ffe2a0', char='352826', coal='f94d19',
    fuel='622e1a', ember='ffd047')


def audit(path, tri, roles):
    """Check cheek registration and integrate clear plan area over actual fires."""
    poles = [tri[roles == role] for role in ('west', 'east')]
    fires = tri[roles == 'char'].reshape(-1, 3)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    errors, areas = [], []
    for x, z, bays, roof in elm.HOUSES:
        for i in range(4*bays):
            centre = z+1.2*(i+.5-2*bays)
            pair = []
            for faces, sign in zip(poles, (1, -1)):
                select = (abs(faces[:, :, 2]-centre) < 1e-6) & (abs(faces[:, :, 0]-x) < 1.2)
                lap = faces[select.all(axis=1)]
                normals = np.cross(lap[:, 1]-lap[:, 0], lap[:, 2]-lap[:, 0])
                assert len(lap) == 10 and (sign*normals[:, 2] > 0).all()
                corners = np.unique(lap.reshape(-1, 3), axis=0)
                assert len(corners) == 12
                pair.append(corners)
            errors.append(np.linalg.norm(pair[0]-pair[1], axis=1).max())
        if not roof:
            continue
        for i in range(bays):
            centre = z+4.8*(i+.5-bays/2)
            fire = fires[(abs(fires[:, 0]-x) < 1) & (abs(fires[:, 2]-centre) < 1)]
            u, _, v = (fire.min(axis=0)+fire.max(axis=0))/2
            assert abs(x-u)+abs(centre-v) < 1e-6
            hit = ((hi[:, 0] > u-.4) & (lo[:, 0] < u+.4) & (hi[:, 1] > .5) &
                   (hi[:, 2] > v-.6) & (lo[:, 2] < v+.6))
            areas.append(.96-projection.rain_sheltered_area(tri[hit], (u, .5, v), .8, 1.2))
    assert len(errors) == 148 and max(errors) < 1e-6
    target = .92*2*3.105*np.tan(np.pi/40)
    assert len(areas) == 34 and np.max(abs(np.array(areas)-target)) < 1e-6
    report = (f'{path} sha256 {sha256(path.read_bytes()).hexdigest()}\n'
              f'{len(errors)} opposed five-facet crown laps, 12 corners per cheek; '
              f'worst mismatch {max(errors):.9g} m\n'
              f'{len(areas)} fires, vertical projection in 0.8 x 1.2 m at y=0.5; clear area '
              f'{min(areas):.9f} to {max(areas):.9f} m2 (design {target:.9f} m2)\n')
    (OUT / f'{NAME}-audit.txt').write_text(report)
    print(report, end='')


def image(pixels, ids):
    pixels[ids < 0] = PAPER
    return Image.fromarray(pixels.clip(0, 255).astype('uint8'))


def ortho(tri, direction, size):
    eye = np.array(direction)/np.linalg.norm(direction)
    right = np.cross([0, 1, 0], eye)
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, np.cross(right, eye), eye])*(size/73)
    origin = np.array([size/2, size/2, 0])
    screen = tri @ basis + origin
    # Back-face cull the intact exterior only; cuts below remain two-sided.
    a, b = screen[:, 1]-screen[:, 0], screen[:, 2]-screen[:, 0]
    front = np.flatnonzero(a[:, 0]*b[:, 1] < a[:, 1]*b[:, 0])
    depth, ids = projection.raster(screen[front], size, size)
    ids[ids >= 0] = front[ids[ids >= 0]]
    return depth, ids, basis, origin


def exterior(tri, rgb):
    # Reproject visible world points into a second depth map for cast shadows.
    depth, ids, camera, offset = ortho(tri, [.61, 1.15, -1], SIZE)
    sun, _, light, centre = ortho(tri, [-.55, .72, -.42], SIZE*2)
    y, x = np.nonzero(ids >= 0)
    screen = np.column_stack([x, y, depth[y, x]])
    u, v, d = ((screen-offset) @ np.linalg.inv(camera) @ light + centre).T
    pixels = rgb[ids].copy()
    lit = np.zeros_like(d)
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        lit += .25*(sun[v.astype(int)+j, u.astype(int)+i] < d+2.4)
    pixels[y, x] *= [.55, .61, .72]+lit[:, None]*[.52, .42, .26]
    return image(pixels, ids)


def interior(tri, rgb):
    # A pinhole cut through one bay. Warm the aisle according to distance
    # from the hearths; keep depth, including the far doorway, from the GLB.
    eye = [0, 1.53, -19.2]
    depth, ids = projection.perspective(tri, eye, [0, 2.28, -15.3], SIZE, SIZE, hfov=91, near=1.15)
    y, x = np.indices(ids.shape)
    scale = np.tan(np.radians(45.5))/600
    d = np.where(ids < 0, 60, depth)
    pitch = np.arctan2(.75, 3.9)
    up = d*(599.5-y)*scale
    height = eye[1]+d*np.sin(pitch)+up*np.cos(pitch)
    along = d*np.cos(pitch)-up*np.sin(pitch)
    radius2 = ((x-599.5)*scale*d)**2+(height-.3)**2+(along % 4.8-2.4)**2
    glow = (1/(.65+radius2))[:, :, None]
    pixels = rgb[ids]*[1.01, .93, .91]+glow*[157, 67, 11]
    haze = np.minimum(d/75, .48)[:, :, None]
    return image(pixels*(1-haze)+haze*[255, 226, 178], ids)


def section(tri, rgb, roles):
    # Cut at a fire. Isolate the half-bay before classifying exit faces:
    # distant posts must not occlude the ground or show through as cut stock.
    ground = roles == 'meadow'
    faces, src = projection._clip_near(tri[~ground], 2.4)
    faces, back = projection._clip_near(faces*[1, 1, -1], -4.8)
    faces[:, :, 2] *= -1
    screen = (faces-[0, 3.12, 0])*[144, -144, -1]+[600, 600, 0]
    with np.errstate(invalid='ignore'):
        _, ids = projection.raster(screen, SIZE, SIZE)
    normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
    cut = normals[ids, 2] > 0
    pixels = rgb[~ground][src[back[ids]]].copy()
    pixels[cut] = [119, 45, 29]
    pixels[ids < 0] = PAPER
    level = (600-np.arange(SIZE)[:, None])/144+3.12
    soil = tri[ground, :, 1]
    pixels[(ids < 0) & (level <= soil.max()) & (level >= soil.min())] = [188, 155, 110]
    return Image.fromarray(pixels.clip(0, 255).astype('uint8'))


def joinery(tri, rgb, roles):
    """One bow at z=-0.6: lap above; crossed bands and girt turn below."""
    z = tri[:, :, 2].mean(axis=1)
    bow = (abs(z+.6) < .2) & np.isin(roles, ['west', 'east', 'under', 'over', 'turn'])
    plate = Image.new('RGB', (SIZE, SIZE), INK)
    for x, y, w, h, direction, centre, span, label in [
        (0, 0, 1200, 490, [.18, .73, -1], [0, 5.84, -.6], 3.12, '01    /    FIVE-FACET CHEEK LAP'),
        (0, 530, 598, 630, [.36, 1, -.64], [0, 6, -.6], .52, '02    /    CROSSING   +   LIFT'),
        (602, 530, 598, 630, [1, .24, -.56], [1.33, 5.63, -.54], .57, '03    /    GIRT SLING'),
    ]:
        keep = bow
        if x:
            keep = bow | ((abs(z+.6) < .2) & (roles == 'sling')) | (roles == 'girt')
        plate.paste(view(tri[keep], rgb[keep], direction, centre, span, (w, h)), (x, y))
        ImageDraw.Draw(plate).text((x+18, y+h+9), label, font_size=17)
    return plate


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{NAME}.glb'
    if '--reload' not in sys.argv:
        COLORS.update(PALETTE)
        export(path, elm.members, emission={'ember': [1., .27, .01]})
    tri, rgb, roles = reload(path)
    audit(path, tri, roles)
    middle = ((abs(tri[:, :, 0]).max(axis=1) < 3.5) & (abs(tri[:, :, 2]).max(axis=1) < 25))
    middle |= roles == 'meadow'
    sheet = Image.new('RGB', (1200, 1260), INK)
    for i, (label, render) in enumerate([
        ('exterior', lambda: exterior(tri, rgb)),
        ('interior', lambda: interior(tri[middle], rgb[middle])),
        ('section', lambda: section(tri[middle], rgb[middle], roles[middle])),
        ('joinery', lambda: joinery(tri[middle], rgb[middle], roles[middle])),
    ]):
        plate = render()
        plate.save(OUT / f'{NAME}-{label}.png')
        x, y = i % 2*600, i//2*630
        sheet.paste(plate.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+13, y+604), f'0{i+1}    /    CANANDAIGUA ELM    {label.upper()}',
                                   font_size=16)
    sheet.save(OUT / f'{NAME}.png')


if __name__ == '__main__':
    main()
