"""North range of the deep Rainwright ward. Dimensions from the outer scarp."""
from .historic import Voids, hull
from .grammar import Bounds


def range_hall(c, back, base):
    front, rear = back - 7, back - 1.2
    spring = base + 4
    doors = Voids(base)
    for x in (-8, -4, 0, 4, 8):
        doors.arch(x, .94, base if not x else base+.86, base+2.45, .26,
                   f'hall.{x}', 'watch_arch')
    c.run('watch', 'x', 0, front+.3, 22, base, spring, .6, doors)
    slots = Voids(base)
    holes = []
    for sign in (-1, 1):
        c.run('watch', 'z', back-3.8, sign*10.7, 5.2, base, spring, .6)
        for station in (2, 6):
            x = sign*station
            slots.rect(x, 1.4, base+.88, 1.64, f'loop.{x}')
            for side in (-1, 1):
                for i in range(4):
                    c.mesh('drum_cap', hull([(x+side*w, base+.88+j*.41, z)
                        for j in (i, i+1) for z, throat in ((rear, .61), (back, .09))
                        for w in (throat, .7)]), splay=x, course=i)

        # Garderobe within a screened end bay: the seat bridges an open drain.
        x = sign*9
        c.run('watch', 'z', rear-1.1, sign*7.55, 2.2, base, spring, .38)
        slots.rect(x, .9, base, .36, f'drain.{x}')
        for side in (-1, 1):
            a, b = sorted((x+side*.45, x+side*.7))
            c.member('watch', a, b, base, base+.36, rear-.78, rear)
            a, b = sorted((x+side*.22, x+side*.7))
            c.member('drum_cap', a, b, base+.36, base+.52, rear-.78, rear, seat=x)
        c.member('watch', x-.45, x+.45, base, base+.36, rear-.78, rear-.66)
        c.member('drum_cap', x-.22, x+.22, base+.36, base+.52, rear-.78, rear-.61)
        c.member('drum_cap', x-.22, x+.22, base+.36, base+.52, rear-.12, rear)

        x = sign*4
        c.member('drum_cap', x-1, x+1, base, base+.14, rear-1.36, rear)
        for side in (-1, 1):
            c.run('watch', 'z', rear-.6, x+side*.84, 1.2, base+.14, base+1.6, .32)
        c.member('drum_cap', x-1, x+1, base+1.6, base+1.86, rear-1.2, rear-.96, lintel=x)
        # First bed rests on lintel and cheeks; shallow successive offsets
        # leave a continuous rectangular flue against the backing wall.
        for i in range(18):
            w = 1-.06*min(i, 9) + (.06 if i == 17 else 0)
            y = base+1.86+i*.27
            z = rear-1.2+.035*min(i, 9)
            if not i:
                for side in (-1, 1):
                    a, b = sorted((x+side*.68, x+side))
                    c.member('watch', a, b, y-.26, y, z+.24, rear)
            for u, v, a, b in ((-w, w, z, z+.21), (-w, w, rear-.21, rear),
                               (-w, .22-w, z+.21, rear-.21), (w-.22, w, z+.21, rear-.21)):
                c.member('drum_cap' if i < 10 or i == 17 else 'watch', x+u, x+v, y, y+.27,
                         a, b, hood=x, course=i)
        # Carry the shortened joist on a header between the two full spans.
        c.member('beam', x-.87, x+.87, spring, spring+.38, rear-1.15, rear-.885, header=x)
        holes.append((x-.46, x+.46, rear-.885, rear))
    c.run('watch', 'x', 0, back-.6, 22, base, spring, 1.2, slots)
    for i in range(-10, 11):
        if abs(i) == 4:
            # Trim at the flue; frame both terrace margins on the rear wall.
            c.member('beam', i-.13, i+.13, spring, spring+.38, rear, back)
        c.member('beam', i-.13, i+.13, spring, spring+.38, front, rear-1.15 if abs(i) == 4 else back,
                 construction='hall joist', cut_position=i)
    c.slab('paving', -11, 11, front, back, spring+.38, spring+.6,
           module=1, cutouts=holes, construction='hall terrace')
    c.battlement(-11, 11, front, back, spring+.6, .8, .95, .66)


def clear(boxes, back, base=.78):
    free = [Bounds((-.72, base+.01, back-7.3), (.72, base+2.2, back-2))]
    for s in (-1, 1):
        for x in (2*s, 6*s):
            free.append(Bounds((x-.08, base+.9, back-1.4), (x+.08, base+2.5, back)))
        x = s*9
        free.extend([Bounds((x-.2, base+.02, back-1.77), (x+.2, base+.34, back)),
                     Bounds((x-.2, base+.03, back-1.77), (x+.2, base+1, back-1.36))])
        x = s*4
        free.append(Bounds((x-.21, base+.16, back-1.85), (x+.21, base+6.8, back-1.45)))
    return not any(b.intersects(f) for b in boxes if b.high[2] > back-7.3 for f in free)


def intact(parts, back):
    from collections import Counter
    for tag, expected in (
        ('header', {-4: 1, 4: 1}), ('lintel', {-4: 1, 4: 1}), ('seat', {-9: 2, 9: 2}),
        ('hood', {-4: 72, 4: 72}), ('splay', {x: 8 for x in (-6, -2, 2, 6)}),
    ):
        if Counter(p.parameters[tag] for p in parts if tag in p.parameters) != expected:
            return False
    return clear(map(Bounds.of, parts), back)
