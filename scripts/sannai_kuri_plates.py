"""python -m scripts.sannai_kuri_plates [--reload] · Aomori, from GLB only."""
from collections import defaultdict
from hashlib import sha256
import sys

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from core.architecture import projection, sannai_kuri as g
from .tenshukaku_plates import COLORS, OUT, export


NAME = 'sannai_kuri'
PATH = OUT / f'{NAME}.glb'
PALETTE = dict(kuri='995838', ledger='c3793b', jaw='783326', cinch='f9bd58',
               split='e2ac6c', climb='a7653c', runner='703923', walk='ca8854',
               mat='b4875d', rushmat='bd9268', stave='743921', tie='944827',
               standard='ab6037', withe='e2ac57', brace='a55226', king='8a4623',
               plate='773e26', ridge='713822', lintel='8a4127', shore='8b502f',
               char='45312c', ember='f66620', sleeper='7f3e29', bench='bf7642',
               binder='603528', wicker='c78a46', splint='f1bf6d', rail='804529',
               stake='964d2a', rack='d58a53', pole='a4542b', batten='874923',
               rush='c8904c', husk='c78641', oat='d9a054', straw='ce9648',
               reed='b77a3d', cap='8c4828', fan='95552b', switch='603526',
               jamb='99532b', screen='692e1c', bark='905336', umber='784428',
               rust='a05d36', porch='62331d', tread='d69054')
SIZE = 1200
INK = '#153338'
PAPER = np.array([246., 236., 211.])
SUN = trimesh.unitize([-.57, .84, .32])


def reload():
    scene = trimesh.load_scene(PATH, process=False)
    parts = defaultdict(list)
    checked = set()
    for i, node in enumerate(sorted(scene.graph.nodes_geometry, key=lambda s: int(s.split('.')[-1]))):
        name, role, index = node.split('.')
        assert name == NAME and i == int(index)
        mat, key = scene.graph[node]
        mesh = scene.geometry[key]
        if key not in checked:
            assert mesh.is_volume and mesh.body_count == 1 and mesh.area_faces.min() > 1e-10, node
            checked.add(key)
        assert bytes(mesh.visual.material.main_color[:3]).hex() == PALETTE[role]
        parts[role].append(trimesh.transform_points(mesh.vertices, mat)[mesh.faces])
    print(sum(map(len, parts.values())), 'solid members;',
          sum(len(t) for run in parts.values() for t in run), 'triangles', flush=True)
    return parts


def audit(parts):
    keys = ('kuri', 'ledger', 'jaw', 'cinch', 'split', 'standard', 'tie')
    assert [len(parts[k]) for k in keys] == [6, 12, 36, 108, 72, 20, 12]
    seats, wraps, tables, joints = [], [], [], []
    for i, level in enumerate(g.LEVELS):
        h = level-g.CROWN
        beams = [t-[0, h, 0] for t in parts['ledger'][4*i:4*i+4]]
        for j, post in enumerate(parts['kuri']):
            origin = np.array([g.AXES[j//2], h, g.ROWS[j%2]])
            n = i*6+j
            p = post-origin
            jaws = [m-origin for m in parts['jaw'][2*n:2*n+2]]
            for k, s in enumerate(g.SIGNS):
                turn = [s, 1, s]
                beam = beams[2*(j%2)+k]-origin*[1, 0, 1]
                seats.append(g.housing(p*turn, beam*turn, jaws[k]*turn))
            for loop in parts['cinch'][6*n:6*n+6]:
                wraps.append(g.binding(p, jaws, loop-origin))
        for log in parts['split'][i*24:i*24+24]:
            tables.extend(g.bedding(log-[0, h, 0], beams))
    for i, post in enumerate(parts['standard']):
        origin = [g.HALL[0]+g.BENTS[i//2], 0, g.HALL[1]+2.24*g.SIGNS[i%2]]
        joints.append(g.shoulder(post-origin, parts['tie'][i//2]-origin))
    error, lands, run = np.array(seats).T
    gap, length, turns, capture = np.array(wraps).T
    diff, plan, fit = np.array(tables).T
    step, bearing = np.array(joints).T
    assert max(error.max(), gap.max(), diff.max(), step.max()) < 2e-6
    np.testing.assert_allclose(lands, .09726184195, atol=1e-6)
    np.testing.assert_allclose(plan, .214*.19, atol=1e-6)
    np.testing.assert_allclose(fit, plan, atol=1e-9)
    np.testing.assert_allclose(turns, 1., atol=1e-6)
    np.testing.assert_allclose(length, 3.681536445, atol=1e-6)
    assert run.min() > .731 and capture.min() > .0609 and bearing.min() > .0892
    text = (f'{PATH} sha256 {sha256(PATH.read_bytes()).hexdigest()}\n'
            f'{len(lands)} gains: {lands.sum():.6f} m2 minimum lands summed, '
            f'{error.max()*1e6:.4f} um worst mismatch, {run.min()*1000:.4f} mm min end reserve\n'
            f'{len(length)} fibre loops: {length.sum():.6f} m inside length, {turns.min():.6f} to '
            f'{turns.max():.6f} turns, {gap.max()*1e6:.4f} um worst support-line error, '
            f'{capture.min()*1000:.4f} mm min jaw reserve\n'
            f'72 split logs, {len(plan)} seats: {fit.sum():.6f} of {plan.sum():.6f} m2 within '
            f'+/-0.5 mm feeler, {diff.max()*1e6:.4f} um peak separation\n'
            f'{len(joints)} pit-house tenons: {bearing.sum():.6f} m2 shoulder, '
            f'{step.max()*1e6:.4f} um worst registration error\n')
    print(text, end='', flush=True)
    (OUT/f'{NAME}-audit.txt').write_text(text)


def label(sheet, x, y, text):
    ImageDraw.Draw(sheet).text((x, y), text, fill='#ffcf82', font_size=17)


def image(rgb, ids=None):
    if ids is not None:
        rgb[ids < 0] = PAPER
    return Image.fromarray(rgb.clip(0, 255).astype('uint8'))


def basis(eye):
    eye = trimesh.unitize(eye)
    right = trimesh.unitize(np.cross([0, 1, 0], eye))
    return np.column_stack((right, np.cross(right, eye), eye))


def faces(parts, sun=SUN):
    tri, rgb = [], []
    for role, stock in parts.items():
        if not stock:
            continue
        t = np.concatenate(stock)
        n = trimesh.triangles.normals(t)[0]
        light = .72+.48*np.maximum(0., n @ sun)+.09*n[:, 1]
        tri.append(t)
        rgb.append(light[:, None]*list(bytes.fromhex(PALETTE[role])))
    return np.concatenate(tri), np.concatenate(rgb)


def surface(t, w, h):
    f = np.flatnonzero(g.vectors(t)[:, 2] < 0)
    z, ids = projection.raster(t[f], w, h)
    hit = ids >= 0
    ids[hit] = f[ids[hit]]
    return z, ids


def exterior(parts):
    t, c = faces(parts)
    # Clip at grade for this view alone. The section shows the full embedment.
    t, source = projection._clip_near(t[:, :, [0, 2, 1]], 0.)
    t, c = t[:, :, [0, 2, 1]], c[source]
    n = 1752
    camera, lamp = basis([-1.46, 1.025, 1]), basis(SUN)
    camera *= (n*.91)/np.ptp((t @ camera)[:, :, :2], axis=(0, 1)).max()
    lamp *= n/51
    v = t @ camera
    mid = np.array([n/2, n/2, 0])
    offset = mid-(v.max(axis=(0, 1))+v.min(axis=(0, 1)))/2
    z, ids = surface(v+offset, n, n)
    centre = [-6, 3, -6]
    atlas, _ = surface((t-centre) @ lamp+mid, n, n)
    # Paper shadow receiver; unproject even off the footprint to ground Y=0.
    inverse = np.linalg.inv(camera)
    pixels = np.empty((n, n, 3))
    for a in range(0, n, 80):
        b = min(a+80, n)
        y, x = np.mgrid[a:b, :n]
        depth = z[a:b].copy()
        air = ids[a:b] < 0
        base = offset[2]-((y-offset[1])*inverse[1, 1])/inverse[2, 1]
        depth[air] = base[air]
        world = (np.stack([x, y, depth], axis=2)-offset) @ inverse
        u, v, d = np.moveaxis((world-centre) @ lamp+mid, -1, 0)
        lit = np.zeros_like(d)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                xx, yy = np.rint(u+i).astype(int), np.rint(v+j).astype(int)
                light = atlas[yy.clip(0, n-1), xx.clip(0, n-1)] < d+1.88
                lit += (light | (xx < 0) | (xx >= n) | (yy < 0) | (yy >= n))/9
        colour = c[ids[a:b]]*([.56, .64, .75]+lit[:, :, None]*[.55, .42, .28])
        colour[air] = PAPER-(1-lit[air, None])*[82, 65, 44]-y[air, None]/n*[23, 20, 22]
        pixels[a:b] = colour
    return image(pixels).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def hall(parts):
    x, z = g.HALL
    return {k: [p-[x, 0, z] for p in group if p[:, :, 2].max() < -7.] for k, group in parts.items()}


def interior(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    t, rgb = faces(hall(parts), [.76, -.18, .62])
    # Through the end gathering space, with the pitched frame overhead.
    depth, ids = projection.perspective(t, [-12.32, 1.24, .62], [1., 2.72, -.65], 1500, 908,
                                        near=.5, hfov=105)
    fade = np.minimum(depth/112., .28)[:, :, None]
    exposure = .71+.52*np.minimum(depth/5., 1.)
    view = image(rgb[ids]*exposure[:, :, None]*(1-fade)+PAPER*fade, ids)
    sheet.paste(view.resize((1200, 724), Image.Resampling.LANCZOS))
    label(sheet, 16, 731, '01   /   RECESSED FLOOR    +    CENTRAL FIRES    /    TEN PAIRS OF CHESTNUT STANDARDS')
    # Remove the near pitch including its rafters. Keep the right fan intact.
    cut = hall(parts)
    for k in set(g.HAY+g.BARK) | {'batten', 'switch', 'fan', 'pole'}:
        cut[k] = [p for p in cut[k] if p[:, :, 2].mean() < 0. or p[:, :, 0].mean() > g.HALF]
    t, rgb = faces(cut)
    view = t @ basis([-.16, .50, 1])
    lo, hi = view.min(axis=(0, 1)), view.max(axis=(0, 1))
    scale = min([1160, 380]/(hi-lo)[:2])
    screen = (view-(lo+hi)/2)*scale+[600, 200, 0]
    _, ids = surface(screen, 1200, 400)
    sheet.paste(image(rgb[ids], ids), (0, 762))
    label(sheet, 16, 1171, '02   /   NEAR SLOPE REMOVED    +    RADIAL SKIRTS AND PROJECTING SMOKE GABLES')
    return sheet


def cut(t, rgb, at, centre, span, w, h, only=False):
    t, src = projection._clip_near(t, at)
    screen = (t-centre)*[1, -1, -1]*(w/span)+[w/2, h/2, 0]
    nz = g.vectors(t)[:, 2]
    keep = abs(nz) > 1e-11
    out = nz[keep] > 0
    screen = screen[keep]
    screen[out, :, 2] += 2e-6*w/span  # exit wins at coincident bearing faces
    _, ids = projection.raster(screen, w, h)
    c = rgb[src[keep][ids]]
    if only:
        ids[~out[ids]] = -1
        c *= 1.23
    else:
        c[out[ids]] = [22, 48, 51]
    return image(c, ids)


def stages(parts):
    return {k: parts[k] for k in ('kuri', 'ledger', 'jaw', 'cinch', 'split', 'walk', 'runner', 'climb')}


def section(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    t, c = faces(stages(parts), [1, .54, .48])
    sheet.paste(cut(t[:, :, [2, 1, 0]]*[-1, 1, 1], c, -2.12, [-.94, 6.31, 0], 10.35, 464, 804))
    label(sheet, 12, 814, 'STAGES   /   4.20 m PITCH    +    ACCESS')
    t, c = faces(hall(parts), [-.78, .66, -.18])
    sheet.paste(cut(t[:, :, [2, 1, 0]]*[-1, 1, 1], c, -1.22, [0., 3.47, 0], 11.85, 732, 576), (468, 0))
    label(sheet, 480, 585, 'PIT DWELLING   /   CROSS CUT THROUGH TIE AND BOTH HEADS')
    posts = parts['kuri']
    a, b = faces({'kuri': posts})
    sheet.paste(cut(a[:, :, [0, 2, 1]]*[1, -1, 1], b, -1.9, [0, 0, 0], 20.5, 732, 192, True), (468, 612))
    label(sheet, 480, 814, 'SIX BASES AT -1.90 m   /   SUPERSTRUCTURES CONJECTURAL')
    sheet.paste(cut(t, c, .023, [0, 3.49, 0], 35.1, 1200, 317), (0, 847))
    label(sheet, 12, 1172, 'LONG CUT    /    BOTH SUNKEN THRESHOLDS    +    THREE FIRES ON AXIS    +    CROWN OPEN AT BOTH ENDS')
    return sheet


def detail(parts, eye, centre, span, w, h):
    t, rgb = faces(parts, [.33, .81, .61])
    screen = (t-centre) @ basis(eye)*(w/span)+[w/2, h/2, 0]
    _, ids = surface(screen, w, h)
    return image(rgb[ids]*1.08, ids)


def joinery(parts):
    sheet = Image.new('RGB', (SIZE, SIZE), INK)
    origin = [0., 4.1, 2.1]
    stock = dict(kuri=parts['kuri'][3:4], ledger=parts['ledger'][2:4],
                 jaw=parts['jaw'][6:8], cinch=parts['cinch'][18:24])
    stock = {k: [m-origin for m in run] for k, run in stock.items()}
    t, c = faces(stock)
    # Keep the left jaw and ledger seated. Withdraw the near pair; lift the
    # top three turns together so one can follow the return behind the post.
    lifted = dict(kuri=stock['kuri'], ledger=[], jaw=[], cinch=[])
    for i, m in enumerate(stock['ledger']):
        for d in (-1, 1):
            m, _ = projection._clip_near(m[:, :, [2, 1, 0]]*[1, 1, d], -.89)
            m = m[:, :, [2, 1, 0]]*[d, 1, 1]
        lifted['ledger'].append(m+[0, 0, i*.386])
        lifted['jaw'].append(stock['jaw'][i]+[0, 0, i*.63])
    for i, m in enumerate(stock['cinch']):
        lifted['cinch'].append(m+[0, .41 if i >= 3 else -.16, 0])
    sheet.paste(detail(lifted, [1, .51, .36], [0, -.19, .25], 2.83, 710, 760))
    label(sheet, 16, 771, 'OPPOSED GAINS   /   DRAW OUT ONE LEDGER AND PRESSURE BAR')
    sheet.paste(cut(t[:, :, [0, 2, 1]]*[1, -1, 1], c, .14, [0, 0, 0], 2.31, 486, 340, True), (714, 0))
    label(sheet, 726, 350, 'FIBRE   /   FREE SPANS AND BEARING FLATS')
    sheet.paste(cut(t[:, :, [2, 1, 0]]*[-1, 1, 1], c, .007, [0, -.23, 0], 1.75, 486, 370, True), (714, 390))
    label(sheet, 726, 771, 'THROUGH WEB   /   SIX CLOSED TURNS')
    # Roll under a projecting log, viewing both teeth at the same end.
    x = g.SLABS[16]
    board = {'split': [parts['split'][16]-[x, 4.1, 2.1]]}
    for i, s in enumerate(g.SIGNS):
        beam = stock['ledger'][i]-[x, .213, 0]
        board.setdefault('ledger', []).append(beam)
    sheet.paste(detail(board, [1, -.45, -.31], [0, -.172, .14], 2.37, 650, 364), (0, 802))
    label(sheet, 16, 1172, 'SPLIT LOG FROM BELOW   /   FOUR DAPS PER LOG')
    board['ledger'] = [m+[0, .213, 0] for m in board['ledger']]
    a, b = faces(board)
    sheet.paste(cut(a[:, :, [2, 1, 0]]*[-1, 1, 1], b, .009, [0, -.177, 0], 1.51, 546, 364, True), (654, 802))
    label(sheet, 666, 1172, 'SEATED   /   TWO 190 mm LANDS AT EACH END')
    return sheet


def main():
    if '--reload' not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        COLORS.update(PALETTE)
        export(PATH, g.members)
    parts = reload()
    audit(parts)
    sheet = Image.new('RGB', (SIZE, SIZE+60), INK)
    for i, render in enumerate((exterior, interior, section, joinery)):
        plate, tag = render(parts), render.__name__
        plate.save(OUT/f'{NAME}-{tag}.png')
        x, y = i%2*600, i//2*630
        sheet.paste(plate.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        label(sheet, x+14, y+605, f'0{i+1}    /    SANNAI MARUYAMA    +    JOMON STUDY    /    {tag.upper()}')
        print(tag, plate.size, flush=True)
    sheet.save(OUT/f'{NAME}.png')


if __name__ == '__main__':
    main()
