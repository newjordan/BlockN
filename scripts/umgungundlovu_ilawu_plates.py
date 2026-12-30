"""python -m scripts.umgungundlovu_ilawu_plates [--reload] · CPU plates from GLB."""
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import phosphor, umgungundlovu_ilawu as g
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'umgungundlovu_ilawu'
PATH = OUT/f'{NAME}.glb'
PALETTE = dict(sapling='9e4726', switch='efb047', skirt='cca04d', prop='73312a',
               night='212137', milk='fff3d0', lagoon='43bfbe', ochre='ffac2c',
               brickred='c93620', bow='8a391e', hood='ae6934', cord='653025',
               brow='904321', plug='80301d', tuft='a95c26', honey='e3ae5c',
               oat='d59e56', straw='e0a358', tawny='c99046', dry='dba661',
               floor='ad6e43', reedmat='bc8054', edge='743524', mat='d09651',
               rush='ffbc64', gate='6c3627', log='865133', pale='924723',
               wood='915833', rail='db924d', twig='ae7336', reed='cf964c', osier='985132')
SIZE = 1200


def reload():
    scene = trimesh.load_scene(PATH, process=False)
    checked, parts, groups = set(), [], []
    nodes = sorted(scene.graph.nodes_geometry, key=lambda n: int(n.split('.')[-1]))
    for i, node in enumerate(nodes):
        name, role, index = node.split('.')
        assert name == NAME and i == int(index)
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if key not in checked:
            assert mesh.is_volume and mesh.body_count == 1 and mesh.area_faces.min() > 1.e-10, node
            checked.add(key)
        assert bytes(mesh.visual.material.main_color[:3]).hex() == PALETTE[role]
        if role == 'sapling' and (not parts or parts[-1][0] != 'sapling'):
            groups.append([])
        member = trimesh.Trimesh(trimesh.transform_points(mesh.vertices, transform),
                                 mesh.faces, process=False)
        parts.append((role, member))
        groups[-1].append((role, member))
    print(len(parts), 'solid members;', sum(len(m.faces) for _, m in parts), 'triangles', flush=True)
    return parts, groups


def select(parts, *roles):
    return [t for role, t in parts if role in roles]


def audit(groups):
    checks, laps, heads, doors, patterns = [], [], [], [], []
    homes = [(0., 0., 0., True), *g.wards()]
    assert len(groups) == len(homes)
    for i, (group, (x, z, bearing, dressed)) in enumerate(zip(groups, homes)):
        h = g.HOUSE if i else g.ILAWU
        members = [(k, (m.triangles-[x, 0, z]) @ g.spin(-bearing)) for k, m in group]
        rods, ties = select(members, 'sapling'), select(members, 'switch')
        assert len(rods) == h.count and len(ties) == h.steps-h.open_rows
        error, area, reserve, side = g.crossing(rods, ties)
        links = g.links(rods, ties)
        np.testing.assert_array_equal(links, side)
        assert (links[:, 0] == -links[:, -1]).all()
        assert (abs(np.diff(links, axis=0)) == 2).all() and (abs(np.diff(links, axis=1)) == 2).all()
        patterns.extend(links.flatten())
        checks.append([v.ravel() for v in (error, area, reserve)])
        bows = select(members, 'bow')
        assert len(bows) == 3*len(h.doors)
        for k, d in enumerate(h.doors):
            doors.append(g.gauge([m @ g.spin(-h.pitch*d) for m in bows[3*k:3*k+3]]))
        if not i:
            posts = select(members, 'prop')
            assert len(posts) == len(g.PROPS)
            for post, (k, j) in zip(posts, g.PROPS):
                turn = g.spin(-h.pitch*(k+.5))
                heads.append(g.fork_fit(rods[k] @ turn, post @ turn, j))
        grass = select(members, *g.GRASS)
        cursor = 0
        if dressed:
            for k in range(h.count):
                for q in range(h.splits):
                    door = (k+(q >= h.splits//2))%h.count in h.doors
                    end = cursor+h.steps-(h.open_rows-1 if door else 0)
                    laps.append(g.weather(grass[cursor:end]))
                    cursor = end
        assert cursor == len(grass)
    err, area, margin = np.concatenate(checks, axis=1)
    gap, cover, seats = np.concatenate(laps, axis=1)
    fork, flat = np.array(heads).T
    diameter = np.array(doors)[:, 2]*2000
    assert max(err.max(), gap.max(), fork.max()) < 2e-6 and margin.min() > .01599
    np.testing.assert_allclose(area, .052*.050, atol=1e-7)
    np.testing.assert_allclose(cover, .104, atol=1e-6)
    np.testing.assert_allclose(diameter, 600., atol=.001)
    text = (f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}\n'
            f'{len(groups)} domes, including one at frame stage; {len(patterns)} switch/rib lands: '
            f'{err.max()*1e6:.4f} um worst mismatch, {area.sum():.6f} m2, '
            f'{margin.min()*1000:.5f} mm min reserve\n'
            f'closed switch to adjacent-rib window links: {patterns.count(1)} positive, '
            f'{patterns.count(-1)} negative, alternating both ways; zero unthreaded\n'
            f'{len(flat)} scribed forks, {flat.sum():.6f} m2 central flats, '
            f'{fork.max()*1e6:.4f} um worst mismatch across flats and bevels\n'
            f'{len(cover)} grass laps, {cover.min()*1000:.5f} to {cover.max()*1000:.5f} mm '
            f'slope cover, {seats.sum():.6f} m2, {gap.max()*1e6:.4f} um worst mismatch\n'
            f'{len(doors)} triple-hoop portals; {diameter.min():.5f} to '
            f'{diameter.max():.5f} mm common round gauge diameter\n')
    print(text, end='', flush=True)
    (OUT/f'{NAME}-audit.txt').write_text(text)


def camera(eye, target, angle, **kwargs):
    return dict(eye_override=eye, target_override=target, hfov=angle, **kwargs)


VIEWS = [
    ('01 / ISIBAYA  +  DOUBLE OVAL  /  COMPRESSED PLAN',
     camera([-77., 67., 40.], [0., -1.8, 22.], 39.)),
    ('02 / ILAWU  +  TWO PROP CIRCLES FROM THE MAIN DOOR',
     camera([.09, 1.14, 3.22], [-.43, 2.18, -1.6], 106., show_grid=False)),
    ('03 / AXIAL SECTION  +  LOW ENTRANCE TO CROWN',
     camera([14., 2.2, 0.], [0, 2.42, 0.], 46., clip_axis='x', clip_at=.013)),
    ('04 / SCRIBED FORK  +  WOVEN HAUNCH',
     camera([1.85, 2.66, 1.39], [2.46, 3.53, 2.46], 56., show_grid=False)),
]


def comparison():
    phosphor.render_phosphor_plate(
        PATH, title='uMgungundlovu  /  Royal enclosure',
        subtitle='ZULU  //  1829-38  //  INTERPRETIVE STUDY   +   BENT SAPLINGS / WOVEN WITHES / LAPPED GRASS',
        output_path=OUT/f'{NAME}.png', command=f'python -m scripts.{NAME}_plates',
        size=(2000, 1440), views=VIEWS)
    print('comparison (2000, 1440) P1', flush=True)


def plate(tag, total, panels):
    """Full-scale detail plates. Panel crops and exploded parts are GLB stock."""
    sheet = Image.new('RGB', (SIZE, SIZE), phosphor.VIEWPORT_BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), f'BLOCKN // uMgungundlovu    /    {tag.upper()}',
              font=phosphor.mono_font(20, 'bold'), fill=phosphor.PHOSPHOR)
    dims = ' x '.join(f'{d:.1f}' for d in total.extents)
    draw.text((14, 40), f'GLB  {total.member_count:,} MEMBERS   /   {total.face_count:,} TRIS   /   '
              f'{dims} m   /   QUALITY PASS', font=phosphor.mono_font(14), fill=phosphor.PHOSPHOR_SOFT)
    for i, (title, x, y, w, h, model, opts) in enumerate(panels):
        draw.rectangle((x, y, x+w-1, y+h-1), outline=phosphor.PHOSPHOR_RULE)
        draw.text((x+12, y+6), title, font=phosphor.mono_font(14, 'bold'), fill=phosphor.PHOSPHOR)
        view = phosphor.render_phosphor_view(model, w-2, h-31, show_axes=i == 0, **opts)
        sheet.paste(view, (x+1, y+30))
    sheet.save(OUT/f'{NAME}-{tag}.png')
    print(tag, sheet.size, 'P1', flush=True)


def details(parts, groups):
    total = phosphor.load_geometry(parts)
    royal = groups[0]
    court = royal+groups[1]+groups[16]
    court += [(k, m) for k, m in parts if k in ('twig', 'osier', 'reed', 'pale') and m.bounds[1, 2] < 5.]
    plate('exterior', total, [
        ('01A  /  ISIBAYA   +   DIVIDED GATE AT RIGHT', 0, 66, 1200, 748, total, VIEWS[0][1]),
        ('01B  /  ROYAL COURT   +   SCREENS', 0, 820, 1200, 380, court,
         camera([5, 7, 22], [0, 2.1, 0], 59.))])
    peeled = [(k, m) for k, m in royal if k not in g.GRASS or m.centroid[2] < -.62]
    bare = [(k, m) for k, m in royal if k in ('sapling', 'plug', 'switch', 'skirt', 'bow')]
    plate('interior', total, [
        ('02A  /  1.14 m EYE   +   22 BANDED PROPS', 0, 66, 1200, 646, royal, VIEWS[1][1]),
        ('02B  /  NEAR GRASS REMOVED', 0, 718, 710, 482, peeled,
         camera([8, 7, 15], [0, 2, 0], 37.)),
        ('02C  /  36 MERIDIANS', 716, 718, 484, 482, bare,
         camera([0, 17, 8], [0, 1.26, 0], 37., show_grid=False))])
    portal = [(k, m) for k, m in royal if k in ('bow', 'cord', 'brow', 'hood') and m.centroid[2] > 4.]
    plate('section', total, [
        ('03A  /  CROWN TO FRONT BOW   +   10 m NOMINAL SPAN', 0, 66, 1200, 658, royal,
         camera([14, 2.25, 0], [0, 2.52, 0], 47., clip_axis='x', clip_at=.013)),
        ('03B  /  THREE DOORS   +   PLAN AT 394 mm', 0, 730, 500, 470, royal,
         camera([0, 18, .01], [0, 0, 0], 40., clip_axis='y', clip_at=.394, show_grid=False)),
        ('03C  /  THREE HOOPS   +   600 mm COMMON ROUND GAUGE', 506, 730, 694, 470, portal,
         camera([1.96, 1.43, 7.32], [0, .35, 5.1], 43., clip_axis='z', clip_at=5.50))])

    # Face the tangent at the fourth switch. Retain true curvature and all
    # offsets. Clip away the far return only, so one can read the threading.
    rods, ties = select(royal, 'sapling'), select(royal, 'switch')
    rotation = g.spin(-4.5*g.ILAWU.pitch)
    a = 4.5*g.ILAWU.rise
    c, s = np.cos(a), np.sin(a)
    tilt = rotation @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])

    def turn(m, frame, lift=0.):
        return trimesh.Trimesh(m.vertices @ frame+[0, lift, 0], m.faces, process=False)

    weave = [turn(m, tilt) for m in rods[3:6]+ties[2:4]]
    prop = turn(select(royal, 'prop')[2], rotation)
    raised = [prop, turn(rods[4], rotation, .115)]
    seated = [prop, turn(rods[4], rotation)]
    # Four shortened nine-course runs, then the first full ten-course run.
    lap = [turn(m, g.spin(-g.ILAWU.pitch/2)) for m in select(royal, *g.GRASS)[37:39]]
    plate('joinery', total, [
        ('04A  /  ALTERNATING LINKS   +   TWO CONTINUOUS SWITCHES CHANGING FACE AT THREE SAPLINGS',
         0, 66, 1200, 570, weave, camera([1.25, .86, 7.46], [0, 0, 4.94], 48.,
         clip_axis='z', clip_at=4.2, clip_keep='ge', thick_edges=True, show_grid=False)),
        ('04B  /  LIFT THE RIB 115 mm', 0, 642, 404, 558, raised,
         camera([-.36, 3.85, 4.24], [0, 3.45, 3.636], 35., show_grid=False)),
        ('04C  /  SCRIBED FORK   +   52 mm FLAT', 410, 642, 392, 558, seated,
         camera([.14, 3.53, 4.24], [0, 3.428, 3.636], 24., clip_axis='z', clip_at=3.636, show_grid=False)),
        ('04D  /  104 mm GRASS LAP', 808, 642, 392, 558, lap,
         camera([.88, 1.31, 5.29], [.04, 1.143, 5.02], 32., clip_axis='x', clip_at=.035, show_grid=False))])


def main():
    if '--reload' not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        COLORS.update(PALETTE)
        export(PATH, g.members)
    parts, groups = reload()
    audit(groups)
    details(parts, groups)
    comparison()


if __name__ == '__main__':
    main()
