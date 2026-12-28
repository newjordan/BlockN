"""The bread quay: twin barrel halls over a flood arcade, south of the cookhouse."""
from collections import Counter
from .historic import Voids
from .grammar import Bounds, paved_below


def bakery(c, X, Y, N):
    def h(y):
        return Y(y-8.8)

    def bed(role, a, b, front, back, low, top, **tags):
        c.slab(role, X(a), X(b), N(-back), N(-front), h(low), h(top), **tags)

    def wall(x, z, width, depth, low, top, holes=None, role='hall', transverse=True):
        if holes is None:
            c.ashlar(role, (X(x), h((low+top)/2), N(-z)), (X(width), h(top-low), N(depth)), bakery=True)
            return
        dims = ('x', X(x), N(-z), X(width), N(depth)) if transverse else (
            'z', N(-z), X(x), N(depth), X(width))
        axis, along, cross, length, thick = dims
        c.run(role, axis, along, cross, length, h(low), h(top), thick, holes, bakery=True)

    # Three water lanes run beneath each nave. The stair grows out of the old wharf.
    bed('basalt', -10, 10, 37, 55, 0, .7)
    for i in range(20):
        z, y = 37.15+.3*i, .88+.18*i
        wall(5, z, 3, .3, .7, y-.14, role='curtain')
        for j in range(3):
            c.member('stair', X(3.5+j), X(4.5+j), h(y-.14), h(y), N(-z-.15), N(-z+.15), bread_step=(i,j))
        for x in (3.3, 6.7):
            wall(x, z, .4, .3, .7, y+.85, role='dress')
    for i in range(5):
        holes = Voids(h(.7))
        for j in range(6):
            holes.arch(X((j-2.5)*3.2), min(X(1.12), h(1.12)), h(.7), h(2.35),
                       min(X(.28), h(.28)), f'flood:{i}:{j}', 'dress')
        wall(0, 43.5+1.75*i, 20, 1, .7, 4, holes, 'curtain')
    bed('pavement', -10, 10, 43, 51, 4, 4.3)
    for i, x in enumerate((-9.5, 0, 9.5)):
        holes = Voids(h(4.3))
        for j in range(2):
            holes.arch(N(1.5-3*j), min(N(1.08), h(1.08)), h(4.3 if not x else 5.35),
                       h(6.7), min(N(.26), h(.26)), f'cross:{i}:{j}', 'firebrick')
        wall(x, 47, 1, 6, 4.3, 8.3, holes, transverse=False)
    for s in (-1, 1):
        x = 4.75*s
        front = Voids(h(4.3))
        for j in range(3):
            door = j == 1 and s == 1
            front.arch(X((j-1)*2.8), min(X(1 if door else .65), h(1)), h(4.3 if door else 5.3),
                       h(6.65), min(X(.26), h(.26)), f'front:{s}:{j}', 'firebrick')
        wall(5*s, 43.5, 10, 1, 4.3, 8.3, front)
        rear = Voids(h(4.3))
        rear.arch(0, min(X(1.35), h(1.35)), h(4.6), h(6.1), min(X(.33), h(.33)), f'fire:{s}', 'firebrick')
        rear.arch(X(3*s), min(X(.72), h(.72)), h(5.32), h(5.85), min(X(.25), h(.25)), f'bake:{s}', 'firebrick')
        wall(5*s, 50.5, 10, 1, 4.3, 8.3, rear)
        for i in range(12):
            ring = Voids(h(8.3))
            ring.arch(0, min(X(4.25), h(4.25)), h(8.3), h(8.35), min(X(.46), h(.46)),
                      f'bread:{s}:{i}', 'firebrick' if i%3 == 0 else 'limestone')
            wall(x, 43+(i+.5)*2/3, 9.5, 2/3, 8.3, 13.3, ring)
        wall(9.75*s, 47, .5, 8, 8.3, 13.3, transverse=False)
        bed('roof', 5*s-5, 5*s+5, 42.8, 51, 13.3, 13.65)

        # Independent hearth stacks; the fireback continues above the roof.
        wall(6.5*s, 52.75, 7, 3.5, .7, 4.3, role='curtain')
        x = 5*s
        bed('basalt', x-2, x+2, 49.35, 50, 4.3, 4.6)
        bed('basalt', x-2, x+2, 51, 54.5, 4.3, 4.6)
        for dx in (-1.75, 1.75):
            wall(x+dx, 52.5, .5, 3, 4.6, 18, role='firebrick', transverse=False)
        wall(x, 54.25, 4, .5, 4.6, 18, role='firebrick')
        wall(x, 51.25, 3, .5, 8.3, 18, role='firebrick')
        for y in (13.7, 17.45, 18):
            bed('dress', x-2.2, x+2.2, 50.8, 54.7, y, y+.25,
                cutouts=[(X(x-1.5), X(x+1.5), N(-54), N(-51.5))])
        # Raised sole, four refractory hoops and closed back, not a painted niche.
        x = s*8
        wall(x, 52.5, 2, 3, 4.3, 5.05, role='curtain')
        bed('dress', x-1, x+1, 51, 54, 5.05, 5.32)
        bed('dress', x-1, x+1, 49.4, 50, 5.05, 5.32)
        for i in range(4):
            hoop = Voids(h(5.32))
            hoop.arch(0, min(X(.72), h(.72)), h(5.32), h(5.85), min(X(.23), h(.23)), f'kiln:{s}:{i}', 'firebrick')
            wall(x, 51.375+.75*i, 2, .75, 5.32, 7, hoop)
        wall(x, 54.25, 2, .5, 4.3, 7)
        bed('roof', x-1, x+1, 51, 54.5, 7, 7.3)


def intact(parts):
    expected = {f'flood:{i}:{j}' for i in range(5) for j in range(6)}
    expected.update(f'cross:{i}:{j}' for i in range(3) for j in range(2))
    for s in (-1, 1):
        expected.update((f'fire:{s}', f'bake:{s}'))
        for name, count in [('front', 3), ('kiln', 4), ('bread', 12)]:
            expected.update(f'{name}:{s}:{i}' for i in range(count))
    keys = Counter(p.parameters['opening_id'] for p in parts if p.parameters.get('bakery') and p.parameters.get('keystone'))
    steps = Counter(tuple(p.parameters['bread_step']) for p in parts if 'bread_step' in p.parameters)
    return keys == Counter(expected) and steps == Counter((i,j) for i in range(20) for j in range(3))


def passage(boxes):
    boxes = [b for b in boxes if b.high[2] > 35]
    lanes = [Bounds((4.5,.7,35.1),(5.5,2.8,37)), Bounds((4.5,4.3,43),(5.5,6.4,46)),
             Bounds((-8.5,4.3,45),(8.5,6.4,46))]
    for i in range(20):
        y, z = .88+.18*i, 37+.3*i
        lanes.append(Bounds((4.5,y,z),(5.5,y+2.1,z+.3)))
    for s in (-1, 1):
        for x in (5*s, 8*s):
            lanes.append(Bounds((x-.5,4.3,46),(x+.5,6.4,49.3)))
        lanes.extend([Bounds((5*s-.6,4.6,49.5),(5*s+.6,6,53)),
                      Bounds((5*s-.6,4.6,52),(5*s+.6,19,53)),
                      Bounds((8*s-.4,5.32,49.5),(8*s+.4,5.84,53.9))])
    return all(paved_below(lane, boxes) and not any(lane.intersects(b) for b in boxes) for lane in lanes)
