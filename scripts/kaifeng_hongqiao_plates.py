"""python -m scripts.kaifeng_hongqiao_plates [--reload]"""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import kaifeng_hongqiao as bridge, projection
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'kaifeng_hongqiao'
PATH = OUT / f'{NAME}.glb'
SIZE = 1200
INK = '#182c38'
PAPER = [243, 233, 207]
PALETTE = dict(three='d27335', four='f7bc60', lock='29888c', bed='874420', sill='622f1b',
               girt='693022', pile='83462c', stringer='7d3723', prop='dd8542', needle='a44d2b',
               plank='e5b06d', elm='ca8b47', ivory='ffedca', ink='19313e', red='d33722',
               gold='efa82e', bamboo='a36c26', jade='239392', indigo='31537c', ochre='ed8631',
               fir='91452a', clay='903429', oak='593827', reed='dfb465', straw='fcd589',
               hull='954422', hemp='885729', keel='45392f', deck='b97c40', axle='efc457',
               mast='a93514', canal='4b9292')


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(PALETTE)
    export(PATH, bridge.members)


def reload():
    scene = trimesh.load_scene(PATH, process=False)
    pieces = defaultdict(list)
    for name in sorted(scene.graph.nodes_geometry, key=lambda name: int(name.split('.')[-1])):
        matrix, key = scene.graph[name]
        role = name.split('.')[1]
        mesh = scene.geometry[key]
        assert mesh.is_volume and mesh.body_count == 1 and mesh.area_faces.min() > 1e-10, name
        assert bytes(mesh.visual.material.main_color[:3]).hex() == PALETTE[role]
        pieces[role].append(trimesh.transform_points(mesh.vertices, matrix)[mesh.faces])
    print(sum(map(len, pieces.values())), 'solid members;',
          sum(len(t) for run in pieces.values() for t in run), 'triangles')
    return pieces


def audit(pieces):
    # One ordered stream per family, grouped by road lane. Recover all contact
    # coordinates and the limiting height from exported triangles only.
    streams = {3: iter(pieces['three']), 4: iter(pieces['four'])}
    assert len(pieces['lock']) == 5
    seats, joints = [], []
    for n, z in bridge.LANES:
        ribs = [next(streams[n]) for _ in range(n)]
        xs = bridge.POLYGONS[n][0][1:-1]
        joints.extend(bridge.continuity(a, b, x) for a, b, x in zip(ribs, ribs[1:], xs))
        for log, x in zip(pieces['lock'], bridge.LOCKS):
            seats.append(bridge.engagement(np.concatenate(ribs), log, x, z, x in xs))
    assert all(next(stream, None) is None for stream in streams.values())
    error, area, stop = np.array(seats).T
    assert max(error.max(), max(joints)) < 3e-6 and stop.min() > .01519
    # Only the rib cage, five transverse logs and deck framing span the fairway.
    frame = np.concatenate([t for role in ('three', 'four', 'lock', 'needle', 'prop', 'stringer', 'plank', 'elm')
                            for t in pieces[role]])
    spar = pieces['mast'][0].reshape(-1, 3)
    pivot = pieces['axle'][0].reshape(-1, 3)
    centre = (pivot.min(axis=0)+pivot.max(axis=0))/2
    h = bridge.soffit(frame, spar[:, 0].min(), spar[:, 0].max())
    line = bridge.soffit(frame, centre[0], centre[0])
    head = spar[spar[:, 1].argmax()]
    dy, dz = (head-centre)[1:]
    travel = np.arcsin((h-centre[1])/np.hypot(dy, dz))-np.arctan2(dy, dz)
    assert .60 < h-head[1] < .62 and 4 < np.degrees(travel) < 5
    report = (f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}\n'
              f'{len(bridge.LANES)} interwoven ribs: {len(pieces["three"])//3} three-stick and '
              f'{len(pieces["four"])//4} four-stick; {len(joints)} mitres, worst separation '
              f'{max(joints)*1e6:.4f} um\n'
              f'{len(seats)} fitted housings on five transverse logs ({len(joints)} split, '
              f'{len(seats)-len(joints)} passing); {area.sum():.6f} m2 of opposed beds, '
              f'worst corner error {error.max()*1e6:.4f} um; least stop area {stop.min()*1e6:.2f} mm2\n'
              f'Fixed-draught straight tow, no roll: full 180 mm mast strip soffit {h:.6f} m; '
              f'centreline {line:.6f} m; mast high point {head[1]:.6f} m; clearance {h-head[1]:.6f} m; '
              f'{np.degrees(travel):.5f} degrees upward rotation from 19 degrees to first touch\n')
    (OUT / f'{NAME}-audit.txt').write_text(report)
    print(report, end='')


SUN = [-.44, .81, .39]


def faces(pieces):
    tri, col = [], []
    for role, stock in pieces.items():
        t = np.concatenate(stock)
        normals = trimesh.triangles.normals(t)[0]
        shade = .60+.48*np.maximum(0, normals @ SUN)+.07*normals[:, 1]
        tri.append(t)
        col.append(shade[:, None]*list(bytes.fromhex(PALETTE[role])))
    return np.concatenate(tri), np.concatenate(col)


def image(rgb, ids):
    rgb[ids < 0] = PAPER
    return Image.fromarray(rgb.clip(0, 255).astype('uint8'))


def camera(t, aim, centre, span, width, height):
    eye = trimesh.unitize(aim)
    right = trimesh.unitize(np.cross([0, 1, 0], eye))
    basis = np.column_stack((right, np.cross(right, eye), eye))*(width/span)
    screen = (t-centre) @ basis+[width/2, height/2, 0]
    return screen, basis


def visible(screen, w, h):
    a, b = screen[:, 1]-screen[:, 0], screen[:, 2]-screen[:, 0]
    front = np.flatnonzero(a[:, 0]*b[:, 1] < a[:, 1]*b[:, 0])
    depth, ids = projection.raster(screen[front], w, h)
    hit = ids >= 0
    ids[hit] = front[ids[hit]]
    return depth, ids


def exterior(pieces):
    tri, col = faces(pieces)
    size = 1800
    aim, focus, span = [.69, .93, 1], [0, 2.5, 0], 46
    origin = [size/2, size/2, 0]
    screen, basis = camera(tri, aim, focus, span, size, size)
    depth, ids = visible(screen, size, size)
    light, sun = camera(tri, SUN, focus, 51, size, size)
    shadow, _ = visible(light, size, size)
    y, x = np.nonzero(ids >= 0)
    u, v, d = ((np.column_stack((x, y, depth[y, x]))-origin) @ np.linalg.inv(basis) @ sun+origin).T
    lit = np.zeros_like(d)
    for i in (0, 1):
        for j in (0, 1):
            lit += .25*(shadow[v.astype(int)+j, u.astype(int)+i] < d+1.9)
    pixels = col[ids]
    pixels[y, x] *= [.53, .64, .79]+lit[:, None]*[.57, .45, .29]
    # Reflect the exported geometry about the top of the water solid.
    water = pieces['canal'][0]
    plane = water[:, :, 1].max()
    dry = len(tri)-len(water)
    reflected = tri[:dry, ::-1]*[1, -1, 1]+[0, 2*plane, 0]
    mirror, _ = camera(reflected, aim, focus, span, size, size)
    _, other = visible(mirror, size, size)
    y, x = np.nonzero(ids >= dry)
    ripple = np.sin(.08*x+1.6*y)+np.cos(.014*x+2.3*y)
    echo = other[(y+4*ripple).astype(int).clip(0, size-1), x]
    wash = np.where((echo < 0)[:, None], [208, 225, 209], col[echo])
    pixels[y, x] = .69*pixels[y, x]+.31*wash+4*ripple[:, None]
    return image(pixels, ids).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def label(canvas, x, y, text):
    ImageDraw.Draw(canvas).text((x, y), text, fill='#ffeab9', font_size=17)


def interior(pieces):
    canvas = Image.new('RGB', (SIZE, SIZE), INK)
    tri, rgb = faces(pieces)
    for y, eye, target, angle, title in [
            (0, [-5.7, 7.98, .48], [3, 8.47, 0], 92, 'STALL ROWS    /    ABOVE THE CROWN'),
            (600, [2.6, .61, 6.5], [-3, 4.8, -1], 98, 'TOWPATH    /    TWO FRONT RIBS CUT AWAY')]:
        if y:
            tri, src = projection._clip_near(tri*[1, 1, -1], -4.37)
            tri, rgb = tri*[1, 1, -1], rgb[src]
        depth, ids = projection.perspective(tri, eye, target, SIZE, 564, hfov=angle, near=.28)
        fog = np.minimum(.42, depth[..., None]/63)
        pixels = rgb[ids]*(1-fog)*[1.18, 1.17, 1.12]+fog*PAPER
        canvas.paste(image(pixels, ids), (0, y))
        label(canvas, 20, y+572, title)
    return canvas


def cut(t, col, at, focus, span, w, h, detail=False):
    """Look towards +Z. First exit surfaces mark stock intersecting the knife."""
    t, src = projection._clip_near(t, at)
    screen = (t-focus)*[1, -1, -1]*(w/span)+[w/2, h/2, 0]
    with np.errstate(invalid='ignore'):
        _, ids = projection.raster(screen, w, h)
    exit_face = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])[:, 2] > 0
    pixels = col[src[ids]]
    if detail:
        pixels[exit_face[ids]] *= 1.25
    else:
        pixels[exit_face[ids]] = [151, 49, 20]
    return image(pixels, ids)


def section(pieces):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    for y, z, name in [(0, -.46, 'THREE STICKS     /     TWO HIGH MITRES'),
                       (365, 0., 'FOUR STICKS     /     THREE HIGH MITRES')]:
        # Retain a single lane, including its needles, crib and the whole logs.
        lane = {r: [t for t in stock if t[:, :, 2].min() <= z+.2 and t[:, :, 2].max() >= z]
                for r, stock in pieces.items() if r not in ('mast', 'canal')}
        t, c = faces({r: stock for r, stock in lane.items() if stock})
        sheet.paste(cut(t, c, z, [0, 3.65, 0], 31, SIZE, 330, True), (0, y))
        label(sheet, 20, y+337, name)
    tri, col = faces(pieces)
    tri = tri[:, :, [2, 1, 0]]*[-1, 1, 1]
    sheet.paste(cut(tri, col, -.025, [0, 5.7, 0], 32, SIZE, 434), (0, 730))
    label(sheet, 20, 1172, 'CROSS SECTION    /    MARKET DECK, MIDDLE LOG AND SHIP CHANNEL')
    return sheet


def joinery(pieces):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    cluster = {}
    for role in ('three', 'four', 'lock'):
        cluster[role] = [t for t in pieces[role] if abs(t[:, :, 0]).min() < .1 or
                         (t[:, :, 0].min() < 0 < t[:, :, 0].max() and role != 'lock')]
        cluster[role] = [t for t in cluster[role] if abs(t[:, :, 2]).min() < 1.3 or role == 'lock']
    tri, rgb = faces(cluster)
    y, _ = bridge.crossing(0)
    # Separate the two families normal to the crown; crop back to six seats.
    t, c = faces({r: [m+[0, lift, 0] for m in cluster[r]]
                  for r, lift in [('three', -.43), ('four', .43), ('lock', 0)]})
    for axis, half in ((0, .86), (2, 1.36)):
        for sign in (-1, 1):
            t[:, :, [axis, 2]] = t[:, :, [2, axis]]
            t[:, :, 2] *= sign
            t, idx = projection._clip_near(t, -half)
            t[:, :, 2] *= sign
            t[:, :, [axis, 2]] = t[:, :, [2, axis]]
            c = c[idx]
    screen, _ = camera(t, [1, .66, .45], [0, y, 0], 4.88, 1200, 762)
    _, ids = projection.raster(screen, 1200, 762)
    sheet.paste(image(c[ids]*1.14, ids))
    label(sheet, 18, 771, 'EXPLODED CROWN    /    SPLIT MITRES ABOVE     +     40 mm STOPS     +     PASSING SADDLES BELOW')
    for i, z in enumerate((-.46, 0.)):
        through = (tri[:, :, 2].min(axis=1) <= z+.18) & (tri[:, :, 2].max(axis=1) >= z)
        # Include the back of the long transverse stock to fill its section.
        through |= np.all(abs(tri[:, :, 0]) < .23, axis=1) & (tri[:, :, 2].min(axis=1) > 5.6)
        centre = [0, y+(-.15 if i == 0 else .15), 0]
        sheet.paste(cut(tri[through], rgb[through], z, centre, 1.26, 599, 369, True), (601*i, 798))
    label(sheet, 18, 1173, 'UNDERSIDE    /    PASSING')
    label(sheet, 620, 1173, 'TOP    /    SPLIT')
    return sheet


def main():
    if '--reload' not in sys.argv:
        build()
    pieces = reload()
    audit(pieces)
    sheet = Image.new('RGB', (1200, 1260), INK)
    for i, render in enumerate([exterior, interior, section, joinery]):
        name = render.__name__
        plate = render(pieces)
        plate.save(OUT / f'{NAME}-{name}.png')
        x, y = i%2*600, i//2*630
        sheet.paste(plate.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        label(sheet, x+16, y+605, f'0{i+1}    /    HONGQIAO     +     BIAN RIVER     /     {name.upper()}')
        print(name, plate.size, flush=True)
    sheet.save(OUT / f'{NAME}.png')


if __name__ == '__main__':
    main()
