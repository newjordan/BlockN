"""python -m scripts.mannheim_multihalle_plates [--reload]"""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import mannheim_multihalle as hall, projection
from .castle_plates import view
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'mannheim_multihalle'
PATH = OUT / f'{NAME}.glb'
SIZE = 1200
INK = '#172b34'
PAPER = [240, 235, 216]
PALETTE = dict(soffit='aa5129', weft='e09848', warp='c77939', crown='ecb65a',
               cleat='c53616', nut='509391', stud='23596b', shoe='345563',
               diagonal='326675', flange='713d23', web='ba6031', fork='92482a',
               linen='fff0cc', welt='dbb77a', lawn='849966', floor='e1c182',
               parquet='cf9d69', maple='ffc479', flute='773819', red='c23421',
               ochre='f89329', iron='233a44')


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(PALETTE)
    export(PATH, hall.members)


def reload():
    """Preserve the indexed stock as well as render triangles for the fit audit."""
    scene = trimesh.load_scene(PATH, process=False)
    pieces = defaultdict(list)
    for name in sorted(scene.graph.nodes_geometry, key=lambda node: int(node.split('.')[-1])):
        matrix, key = scene.graph[name]
        m = scene.geometry[key]
        assert m.is_volume, name
        role = name.split('.')[1]
        assert bytes(m.visual.material.main_color[:3]).hex() == PALETTE[role]
        v = trimesh.transform_points(m.vertices, matrix)
        pieces[role].append((v, v[m.faces]))
    print(sum(map(len, pieces.values())), 'solid members;',
          sum(len(t) for run in pieces.values() for _, t in run), 'triangles')
    return pieces


def audit(pieces):
    net = hall.Net()
    count = net.inside.sum()
    index = np.full(net.inside.shape, -1)
    index[net.inside] = np.arange(count)
    studs = np.array([v for v, _ in pieces['stud']]).reshape(count, 4, 8, 3)
    errors, beds, slots, pilots = [], [], [], []
    for axis in (0, 1):
        low, high = (pieces[hall.LAYERS[k]] for k in (axis, axis+2))
        runs = list(net.runs(axis))
        assert len(low) == len(runs) == len(high)
        ids = np.concatenate([index[i, j+hall.MID] for i, j in runs])
        pins = studs[ids]
        centres = pins[:, 2].mean(axis=1)
        rise = (pins[:, 3]-pins[:, 2]).mean(axis=1)/.248
        for layer, stream in [(axis, low), (axis+2, high)]:
            stock = np.concatenate([v for v, _ in stream]).reshape(count, 2, 12, 3)
            errors.extend(np.linalg.norm(stock[:, face, :4].mean(axis=1)-centres-.055*(layer+face)*rise,
                                         axis=1) for face in (0, 1))
            limits = hall.slot_limits(stock, pins)
            (slots if layer in (0, 3) else pilots).append(limits)
        for k, ((v, a), (_, b)) in enumerate(zip(low, high)):
            # Eight bridge triangles after the annuli, then four end caps.
            start = 44*(len(v)//24)
            a, b = [t[start:-4].reshape(-1, 8, 3, 3)[k%4::4] for t in (a, b)]
            beds.append(np.concatenate((a[:, 2:4], b[:, :2]), axis=1))
    # Opposite winding reverses the order of the two triangles in each patch.
    cheeks = np.array([t[[3, 2, 7, 6]] for _, t in pieces['cleat']])
    beds = np.concatenate(beds)
    assert cheeks.shape == beds.shape
    mismatch = hall.contact_error(cheeks.reshape(-1, 3, 3), beds.reshape(-1, 3, 3))
    tri = cheeks.reshape(-1, 3, 3)
    area = .5*np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum()
    pilot, slot = np.concatenate(pilots), np.concatenate(slots)
    assert np.max(errors) < 6e-6 and mismatch.max() < 6e-6
    assert pilot.min() > .001 and slot[:, 2].min() > .001 and slot[:, :2].min() > .010
    report = (f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}\n'
              f'{count} four-ply crossings; worst table centre error {np.max(errors)*1e6:.4f} um\n'
              f'{len(slot)} slots and {len(pilot)} pilots; minimum side clearance '
              f'{min(pilot[:, 2].min(), slot[:, 2].min())*1000:.5f} mm\n'
              f'pin travel in slotted plies, both senses: {slot[:, :2].min()*1000:.5f} to '
              f'{slot[:, :2].max()*1000:.5f} mm (before blocking)\n'
              f'{len(cheeks)} shear blocks, {len(tri)} opposed triangles; contact area {area:.6f} m2; '
              f'worst mismatch {mismatch.max()*1e6:.4f} um\n')
    (OUT / f'{NAME}-audit.txt').write_text(report)
    print(report, end='')


def faces(pieces):
    tris, rgb = [], []
    for role, solids in pieces.items():
        t = np.concatenate([t for _, t in solids])
        n = hall.unit(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]))
        lum = .62+.46*np.maximum(0, n @ [-.5, .78, .36])
        tris.append(t)
        rgb.append(lum[:, None]*list(bytes.fromhex(PALETTE[role])))
    return np.concatenate(tris), np.concatenate(rgb)


def image(pixels, ids):
    pixels[ids < 0] = PAPER
    return Image.fromarray(pixels.clip(0, 255).astype('uint8'))


def exterior(tri, rgb):
    # Supersample the fine net; sample its shadow from a separate depth map.
    size = 2160
    origin = [size/2, size/2, 0]

    def camera(direction):
        eye = hall.unit(direction)
        right = hall.unit(np.cross(hall.UP, eye))
        basis = np.column_stack((right, np.cross(right, eye), eye))*(size/84)
        screen = (tri-[31.5, 2, 0]) @ basis+origin
        a, b = screen[:, 1]-screen[:, 0], screen[:, 2]-screen[:, 0]
        front = np.flatnonzero(a[:, 0]*b[:, 1] < a[:, 1]*b[:, 0])
        z, ids = projection.raster(screen[front], size, size)
        ids[ids >= 0] = front[ids[ids >= 0]]
        return basis, z, ids

    light, sun, _ = camera([-.5, .78, .36])
    basis, z, ids = camera([.81, .96, 1])
    y, x = np.nonzero(ids >= 0)
    xyz = np.column_stack((x, y, z[y, x]))
    u, v, d = ((xyz-origin) @ np.linalg.inv(basis) @ light+origin).T
    lit = np.zeros_like(d)
    for i in (0, 1):
        for j in (0, 1):
            lit += .25*(sun[v.astype(int)+j, u.astype(int)+i] < d+1.8)
    pixels = rgb[ids]
    pixels[y, x] *= [.56, .63, .78]+lit[:, None]*[.55, .46, .31]
    return image(pixels, ids).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def interior(tri, rgb):
    # Cut away the small hall and sight under the neck toward the soundboard.
    keep = tri[:, :, 0].min(axis=1) < 31
    depth, ids = projection.perspective(tri[keep], [30, 1.68, 1], [15, 7.8, .3], SIZE, SIZE,
                                        hfov=86, near=.85)
    pixels = rgb[keep][ids]*[1.15, 1.14, 1.12]
    haze = np.minimum(.36, depth[..., None]/103)
    return image((1-haze)*pixels+haze*[233, 221, 178], ids)


def cut(tri, rgb, start, end, width, height, span, level, *, detail=False):
    """Two parallel cuts; colour the first exit surfaces of severed stock."""
    mask = (tri[:, :, 2].max(axis=1) >= start) & (tri[:, :, 2].min(axis=1) <= end)
    t, i = projection._clip_near(tri[mask], start)
    t, j = projection._clip_near(t*[1, 1, -1], -end)
    screen = (t-[0, level, 0])*[1, -1, 1]*(width/span)+[width/2, height/2, 0]
    with np.errstate(invalid='ignore'):
        _, ids = projection.raster(screen, width, height)
    normal = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    pixels = rgb[mask][i[j[ids]]]
    back = normal[ids, 2] > 0
    if detail:
        pixels[back] *= 1.20  # distinguish cut metal from wood at the bore
    else:
        pixels[back] = [138, 48, 24]
    return image(pixels, ids)


def label(plate, pos, text):
    ImageDraw.Draw(plate).text(pos, text, fill='#f6e7c4', font_size=17)


def section(tri, rgb):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    sheet.paste(cut(tri-[31.5, 0, 0], rgb, 0, 2.7, 1200, 330, 74, 7.25), (0, 0))
    label(sheet, (20, 340), 'A    /    MAIN HALL     +     SADDLE     +     FESTIVAL COURT')
    # Look along X, using -Z for right to preserve handedness.
    for y, x, title in [(370, 16.5, 'B    /    CONCERT BOWL'), (785, 50.5, 'C    /    FABRIC GORES')]:
        strip = abs(tri[:, :, 0].mean(axis=1)-x) < 4
        strip |= np.ptp(tri[:, :, 0], axis=1) > 4
        t = tri[strip][:, :, [2, 1, 0]]*[-1, 1, 1]
        sheet.paste(cut(t, rgb[strip], x, x+1.8, 1200, 375, 53, 7.2), (0, y))
        label(sheet, (20, y+385), title)
    return sheet


def joinery(pieces):
    net = hall.Net()
    # Pick a blocked span near the inflection. Develop the cuts in its own
    # local frame, not the global axes of the building.
    k, (_, j) = next((k, run) for k, run in enumerate(net.runs(0)) if run[1] == 0)
    station = 80+k%4
    f = net.frames(station, j)
    plate = Image.new('RGB', (SIZE, SIZE), INK)
    selected = {}
    for role in (*hall.LAYERS, 'cleat', 'stud', 'nut'):
        tri = np.concatenate([t for _, t in pieces[role]])
        keep = (abs(tri.mean(axis=1)-f[0]) < 1.5).all(axis=1)
        selected[role] = [(None, (tri[keep]-f[0]) @ f[1:].T)]
    local, colour = faces(selected)
    plate.paste(view(local, colour, [.4, .72, -1], [.25, 0, 0], 1.12, (1200, 530)))
    label(plate, (18, 540), '01    /    SHEAR BLOCK     +     PAIR OF CLAMPED CROSSINGS')
    lifts = dict(soffit=-.21, weft=-.07, warp=.07, crown=.21, nut=.31, stud=-.43)
    exploded = {}
    for role, rise in lifts.items():
        t = selected[role][0][1]
        t = t[abs(t.mean(axis=1)).max(axis=1) < .30]
        exploded[role] = [(None, t+[0, rise, 0])]
    t, c = faces(exploded)
    plate.paste(view(t, c, [.55, .67, -1], [0, -.05, 0], .97, (599, 590)), (0, 570))
    plate.paste(cut(local, colour, 0, .07, 599, 590, .34, 0, detail=True), (601, 570))
    label(plate, (18, 1170), '02    /    SLOTS OUTSIDE     +     PILOTS INSIDE')
    label(plate, (618, 1170), '03    /    SECTION THROUGH PIN')
    return plate


def main():
    if '--reload' not in sys.argv:
        build()
    pieces = reload()
    audit(pieces)
    tri, rgb = faces(pieces)
    sheet = Image.new('RGB', (1200, 1260), INK)
    for i, render in enumerate([exterior, interior, section, joinery]):
        name = render.__name__
        plate = render(pieces) if render == joinery else render(tri, rgb)
        plate.save(OUT / f'{NAME}-{name}.png')
        x, y = i%2*600, i//2*630
        sheet.paste(plate.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        label(sheet, (x+16, y+605), f'0{i+1}    /    MANNHEIM    1975      {name.upper()}')
        print(name, plate.size, flush=True)
    sheet.save(OUT / f'{NAME}.png')


if __name__ == '__main__':
    main()
