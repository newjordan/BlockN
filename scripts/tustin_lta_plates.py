"""python -m scripts.tustin_lta_plates [--reload] · CPU, raw GLB stock only."""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import phosphor, tustin_lta as g
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'tustin_lta'
PATH = OUT/f'{NAME}.glb'
PALETTE = dict(chord='ad6134', fish='e8a35f', ring='96afb9', bolt='536279',
               web='bd783d', post='995527', sleeper='773920', bent='b9b3a3',
               tie='884428', hanger='964822', crosshead='a86943', cleat='b57833',
               wind='d09059', deck='868c82', daylight='7bb5c3', purlin='864822',
               walk='cc894c', rail='a45829', trolley='462d2c', flange='584245',
               skirt='817569', mullion='624536', eave='f2eddc', louvre='343944',
               curb='5a6469', hood='994936', fan='838980', tower='adac9f',
               transom='96958e', strut='a7a490', box='817673', boxpost='60412e',
               boxweb='a9693a', fascia='9ba49a', edge='a6886f', track='515660',
               guide='753828', shoe='767f88', wheel='2c323d', bogie='677583',
               stile='854729', girt='bc7751', stud='a45635', diagonal='cf975f',
               light='67a7b9', bar='dddbcf', skin='717879', **{'return': '817569'})


def reload():
    scene = trimesh.load_scene(PATH, process=False)
    stock, checked = [], set()
    nodes = sorted(scene.graph.nodes_geometry, key=lambda n: int(n.split('.')[-1]))
    for i, node in enumerate(nodes):
        name, role, index = node.split('.')
        assert name == NAME and int(index) == i
        mat, key = scene.graph[node]
        mesh = scene.geometry[key]
        if key not in checked:
            assert mesh.is_volume and mesh.body_count == 1 and mesh.area_faces.min() > 1e-10, node
            checked.add(key)
        assert bytes(mesh.visual.material.main_color[:3]).hex() == PALETTE[role]
        member = trimesh.Trimesh(trimesh.transform_points(mesh.vertices, mat), mesh.faces, process=False)
        stock.append((role, member))
    print(len(stock), 'solid members;', sum(len(m.faces) for _, m in stock), 'triangles', flush=True)
    return stock


def bridging(parts):
    panels = []
    c = w = 0
    for bay in range(50):
        cross = bay%10 in (0, 9)
        count = 4 if cross else 3
        for i in (range(20) if cross else g.K_PANELS):
            j = 40*bay+i
            panels.append(g.wind_fit(parts['chord'][j], parts['chord'][j+40],
                                     parts['cleat'][c:c+count], parts['wind'][w:w+2]))
            c += count
            w += 2
    assert c == len(parts['cleat']) == 1520 and w == len(parts['wind']) == 880
    lap = np.concatenate([p.lap for p in panels])
    gap = max(p.gap for p in panels)
    margin = min(p.margin for p in panels)
    layer = min(p.separation for p in panels)
    np.testing.assert_allclose(lap, .0448, atol=1.e-6)
    assert gap < 1.e-6 and margin > .02799 and layer > .00399
    return (f'{c} cleats: {lap.sum():.6f} m2 chord lap, max axial error {gap*1e6:.4f} um; '
            f'{w} wind braces: min end margin {margin*1000:.5f} mm, min layer gap {layer*1000:.5f} mm\n')


def audit(stock):
    parts = defaultdict(list)
    leaves = []
    on_track = False
    for role, m in stock:
        parts[role].append(m.vertices)
        if role == 'track':
            on_track = True
        if role == 'fan':
            on_track = False
        if on_track and role not in ('track', 'guide'):
            if role == 'shoe' and len(parts[role])%2:
                leaves.append([])
            leaves[-1].append(m.vertices)
    assert len(leaves) == 12
    assert [len(parts[k]) for k in ('chord', 'fish', 'ring', 'bolt')] == [2040, 1938, 3876, 3876]
    f = g.splice_fit(*(parts[k] for k in ('chord', 'fish', 'ring', 'bolt')))
    for margin, expected in zip(f, (.001, .001, .001, .0025, .018, .004, 0.)):
        np.testing.assert_allclose(margin, expected, atol=1.e-6)
    feet, joints = [], []
    for i in range(51):
        chords = parts['chord'][40*i:40*i+40]
        for j, s in enumerate(g.SIDES):
            feet.append(g.heel_fit(s, parts['sleeper'][2*i+j], chords[19*j], chords[19*j+20]))
        for start in (0, 20):
            run = chords[start:start+20]
            for a, b in zip(run, run[1:]):
                end = a[4:8] if len(a) == 80 else a[8:12]
                joints.append(np.linalg.norm(end-b[:4], axis=1).max())
    err, area, reserve, dx = np.array(feet).T
    assert max(joints) < 1.e-6 and err.max() < 1.e-6 and reserve.min() > .29999
    assert np.all(dx[::2] > 0) and np.all(dx[1::2] < 0)

    # Bring both ends into one right-handed elevation for the guide gauge.
    # At -Z measure forward from closed; at +Z measure the return stroke.
    assert [len(parts[k]) for k in ('guide', 'shoe', 'track', 'wheel')] == [12, 24, 6, 48]
    sweep, treads, lanes, closed, opened = [], [], [], [], []
    for end, sign in enumerate(g.SIDES):
        orient = [1., 1., sign]
        bounds = []
        for lane in range(3):
            j = 3*end+lane
            guide = [v*orient for v in parts['guide'][2*j:2*j+2]]
            rail = parts['track'][j]*orient
            envelope = []
            for side_index, s in enumerate(g.SIDES):
                k = 2*j+side_index
                x, travel = g.travel(lane, s)
                stroke = -sign*travel
                for vertices in parts['shoe'][2*k:2*k+2]:
                    sweep.append(g.sweep(vertices*orient, guide, stroke))
                for v in parts['wheel'][4*k:4*k+4]:
                    wheel = v*orient
                    assert wheel[:, 0].min()+min(0., stroke) > rail[:, 0].min()
                    assert wheel[:, 0].max()+max(0., stroke) < rail[:, 0].max()
                    treads.append([wheel[:, 1].min()-rail[:, 1].max(),
                                   rail[:, 2].min()-wheel[:, 2].min(), wheel[:, 2].max()-rail[:, 2].max()])
                panel = np.vstack(parts['stile'][2*k:2*k+2])*orient
                a, b = panel[:, 0].min(), panel[:, 0].max()
                np.testing.assert_allclose([b-a, (a+b)/2], [g.WIDTH, x+end*travel], atol=1e-6, rtol=0.)
                closed.append(min(s*a, s*b)-s*end*travel)
                opened.append(min(s*a, s*b)+s*(1-end)*travel)
                envelope.extend((np.vstack(leaves[k])*orient)[:, 2])
            bounds.append((min(envelope), max(envelope)))
        lanes.extend(b[0]-a[1] for a, b in zip(bounds, bounds[1:]))
    clearance, first, last, overlap = np.array(sweep).T
    assert np.isposinf(first).all() and np.isneginf(last).all()
    assert min(lanes) > .41499 and abs(min(closed)) < 1.e-6
    np.testing.assert_allclose(clearance, .008, atol=1.e-6)
    np.testing.assert_allclose(overlap, .390, atol=1.e-6)
    ride, left, right = np.array(treads).T
    assert abs(ride).max() < 1.e-6 and min(left.min(), right.min()) > .01999
    text = (f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}\n'
            f'51 parabolic arches; {len(joints)} butt joints, max arris mismatch {max(joints)*1e6:.4f} um\n'
            f'{len(f.wall)} split rings: minimum boss / wall / floor clearance '
            f'{f.boss.min()*1000:.5f} / {f.wall.min()*1000:.5f} / {f.floor.min()*1000:.5f} mm; '
            f'min bite {f.bite.min()*1000:.5f} mm each side, min split {f.split.min()*1000:.5f} mm\n'
            f'min shank clearance {f.bore.min()*1000:.5f} mm; max clamp error {f.clamp_error.max()*1e6:.4f} um\n'
            f'{len(err)} twin raked sleepers: {area.sum():.6f} m2 toe area, max mismatch '
            f'{err.max()*1e6:.4f} um; {dx.min()*1000:.4f} to {dx.max()*1000:.4f} mm signed lift throw\n'
            f'{bridging(parts)}'
            f'{len(sweep)} shoes through full stroke: {clearance.min()*1000:.5f} mm minimum side gap, '
            f'{overlap.min()*1000:.5f} mm minimum engagement, zero fouls\n'
            f'{len(ride)} wheel treads: {abs(ride).max()*1e6:.4f} um worst rail mismatch; '
            f'{min(lanes)*1000:.4f} mm minimum lane separation; '
            f'{2*min(opened):.6f} m parked stile clearance at door plane\n')
    print(text, end='', flush=True)
    (OUT/f'{NAME}-audit.txt').write_text(text)


def camera(eye, target, angle, **opts):
    return dict(eye_override=eye, target_override=target, hfov=angle, **opts)


VIEWS = [
    ('01 / BUILDING 29   +   1,088 FT OVER PORTALS',
     camera([-286., 164., 322.], [0., 16., 39.], 40.)),
    ('02 / TWIN WALKS ABOVE THE CLEAR FLOOR',
     camera([-12., 8., 142.], [0., 23., 53.], 101.)),
    ('03 / TRANSVERSE CUT   +   SIX LEAVES CLOSED BEYOND',
     camera([0., 24., -10.], [0., 26.7, -127.], 47., clip_axis='z', clip_at=-127.)),
    ('04 / INNER CHORD   +   FISH AT THE CATWALK SUSPENSION',
     camera([6.65, 47.42, 155.34], [5.46, 46.47, 152.51], 42., show_grid=False, thick_edges=True)),
]


def comparison():
    phosphor.render_phosphor_plate(
        PATH, title='Tustin   /   Airship hangar No. 2',
        subtitle='NAS SANTA ANA  //  1942-43  //  INTERPRETATION   +   DOUGLAS FIR / STEEL SPLIT RINGS / THREE-LANE DOORS',
        output_path=OUT/f'{NAME}.png', command=f'python -m scripts.{NAME}_plates',
        size=(2000, 1440), views=VIEWS)
    print('comparison (2000, 1440) P1', flush=True)


def draw(tag, total, panels):
    sheet = Image.new('RGB', (1200, 1200), phosphor.VIEWPORT_BG)
    pen = ImageDraw.Draw(sheet)
    pen.text((15, 10), 'BLOCKN // TUSTIN   +   NAS SANTA ANA     /     '+tag.upper(),
             font=phosphor.mono_font(20, 'bold'), fill=phosphor.PHOSPHOR)
    dims = ' x '.join(f'{d:.1f}' for d in total.extents)
    pen.text((15, 39), f'GLB  {total.member_count:,} MEMBERS   /   {total.face_count:,} TRIS   /   '
             f'{dims} m   /   QUALITY PASS', font=phosphor.mono_font(14), fill=phosphor.PHOSPHOR_SOFT)
    for i, (title, x, y, w, h, model, opts) in enumerate(panels):
        pen.rectangle((x, y, x+w-1, y+h-1), outline=phosphor.PHOSPHOR_RULE)
        pen.text((x+11, y+6), title, font=phosphor.mono_font(14, 'bold'), fill=phosphor.PHOSPHOR)
        image = phosphor.render_phosphor_view(model, w-2, h-31, show_axes=not i, **opts)
        sheet.paste(image, (x+1, y+30))
    sheet.save(OUT/f'{NAME}-{tag}.png')
    print(tag, sheet.size, 'P1', flush=True)


def details(parts):
    total = phosphor.load_geometry(parts)
    front, rib, hall, back = [], [], [], []
    for k, m in parts:
        z = m.vertices[0, 2]
        if z > 151.9:
            front.append((k, m))
        if -1. < z < 1. and np.ptp(m.vertices[:, 2]) < 1.2:
            rib.append((k, m))
        if -28. < z < 28. and k not in ('deck', 'daylight', 'skirt', 'louvre', 'hood'):
            hall.append((k, m))
        if z < -157.:
            back.append((k, m))
    draw('exterior', total, [
        ('01A  /  A THOUSAND FEET OF BARREL   +   OPEN STACKS AT RIGHT', 0, 66, 1200, 704, total, VIEWS[0][1]),
        ('01B  /  SPLAYED HOOD   +   TWO THREE-DEEP POCKETS', 0, 776, 600, 424, front,
         camera([-41, 14, 261], [0, 23, 160], 54.)),
        ('01C  /  CLOSED END   +   GUIDE GIRDER', 606, 776, 594, 424, back,
         camera([13, 24, -276], [0, 22, -163], 49.))])
    draw('interior', total, [
        ('02A  /  HANGAR FLOOR   +   TROLLEY LINES', 0, 66, 1200, 730, total, VIEWS[1][1]),
        ('02B  /  K AND X WIND BAYS   +   CASSETTES LIFTED', 0, 802, 735, 398, hall,
         camera([35., 55., 50.], [0., 34., 0.], 86., clip_axis='y', clip_at=49., show_grid=False)),
        ('02C  /  WALK EYE   +   HANGERS', 741, 802, 459, 398, hall,
         camera([5.46, 43.7, 21.], [5.46, 43.9, 3.], 87., show_grid=False))])
    section(total, rib, front)
    joinery(total, rib)


def section(total, rib, front):
    slippers = [(k, m) for k, m in rib if m.vertices[:, 0].max() < -31.]
    trucks = [m for k, m in front if k in ('wheel', 'track', 'bogie')]
    guides = [m for k, m in front if k in ('shoe', 'guide')]
    draw('section', total, [
        ('03A  /  STATION 25   +   ISOLATED TRANSVERSE FRAME', 0, 66, 1200, 733, rib,
         camera([0., 26., 200.], [0., 26., 0.], 28., thick_edges=True)),
        ('03B  /  A BENT   +   RAKED TOES', 0, 805, 432, 395, slippers,
         camera([-38., 7.5, 16.], [-42., 4.4, 0.], 41.)),
        ('03C  /  THREE LANES', 438, 805, 352, 395, trucks,
         camera([37.8, 2.17, 164.55], [34.88, .55, 163.41], 54., show_grid=False,
                clip_axis='x', clip_at=36., thick_edges=True)),
        ('03D  /  GUIDE SHOES', 796, 805, 404, 395, guides,
         camera([37.18, 37.64, 164.38], [34.88, 36.3, 163.41], 66., show_grid=False,
                clip_axis='x', clip_at=35.34, thick_edges=True))])


def joinery(total, rib):
    # Isolate the first splice east of the crown. Open it along the clamp
    # axes and turn the assembly to expose the otherwise buried annuli.
    def select(key):
        return [m for k, m in rib if k == key]

    pair = select('chord')[10:12]
    fish = select('fish')[10]
    rings = select('ring')[20:22]
    bolts = select('bolt')[20:22]
    offset = g.moved
    opened = [*pair, *(offset(m, dz=.20) for m in rings), offset(fish, dz=.45),
              *(offset(m, dz=.93) for m in bolts)]
    x, y, _ = rings[0].vertices.mean(axis=0)
    bed = [pair[0], offset(rings[0], dz=.072)]
    draw('joinery', total, [
        ('04A  /  OPEN A CROWN HAUNCH ALONG THE BOLT AXES    +    FISH / SPLIT RINGS / MILLED BUTT',
         0, 66, 1200, 573, opened,
         camera([7.75, 52.41, 2.62], [6.56, 50.32, .59], 54., show_grid=False)),
        ('04B  /  RING LIFTED 72 mm', 0, 645, 398, 555, bed,
         camera([x+.14, y-.21, .385], [x, y, .151], 34., show_grid=False)),
        ('04C  /  4 mm SPLIT', 404, 645, 390, 555, [rings[0]],
         camera([x+.081, y+.091, .346], [x, y, .12], 34., show_grid=False, thick_edges=True)),
        ('04D  /  19 mm GROOVE IN EACH FACE', 800, 645, 400, 555, [pair[0], rings[0], fish, bolts[0]],
         camera([x+.54, y-.08, .094], [x, y, .058], 40., show_grid=False,
                clip_axis='x', clip_at=x))])


def main():
    if '--reload' not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        COLORS.update(PALETTE)
        export(PATH, g.members)
    stock = reload()
    audit(stock)
    details(stock)
    comparison()


if __name__ == '__main__':
    main()
