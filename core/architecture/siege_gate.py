"""The Harrow: three parallel barrels ahead of the Rainwright shell keep."""
from collections import Counter
import math

from .grammar import Bounds
from .historic import Voids, oriented_profile


def compose(c):
    f = -c.d/2 - 14
    c.slab('paving', -10, 10, f-2, f+14, 0, .15)
    start = len(c.placements)
    # Equal spans let the central piers take thrust from both sides. Break
    # only the middle barrel at two stations; bridge its haunches with flags.
    for x in (-5, 0, 5):
        for i in range(20):
            z = f+i*.5
            if not x and i in (8, 14):
                for s in (-1, 1):
                    a, b = sorted((s*.45, s*2.5))
                    c.member('drum_cap', a, b, 4.5, 4.9, z, z+.5, slot_bridge=i)
                continue
            c.arch_head('watch', 'x', x, z+.25, .5, 2, 2.4, .5,
                        voussoir_role='watch_arch', lower_ring=(x, i))
        c.slab('paving', x-2.5, x+2.5, f, f+10, 4.9, 5.1,
               cutouts=[] if x else [(-.45, .45, f+i, f+i+.5) for i in (4, 7)])
        for i in range(18):
            c.arch_head('watch', 'x', x, f+.75+i*.5, .5, 2, 7.9, .5,
                        voussoir_role='watch_arch', upper_ring=(x, i))
    for s in (-1, 1):
        c.run('watch', 'z', f+5, s*2.5, 10, 0, 2.4, 1)
        c.run('watch', 'z', f+5, s*7.5, 10, 0, 2.4, 1)
        c.run('watch', 'z', f+5, s*7.75, 10, 2.4, 5.1, .5)
        # Close the guardroom ends below the arch with a loop and rear door.
        for rear in (False, True):
            v = Voids(0)
            if rear:
                v.rect(0, 1.6, 0, 2.2, 'guard door')
            else:
                v.rect(0, .24, .7, 1.45, 'guard loop')
            c.run('watch', 'x', s*5, f+(.3 if not rear else 9.7), 4, 0, 2.4, .6, v)
            # Match the fifteen voussoirs' two inner chords per stone.
            for j in range(15):
                fan = [(0, 2.4)]
                for k in (2*j, 2*j+1, 2*j+2):
                    angle = math.pi*k/30
                    fan.append((2*math.cos(angle), 2.4+2*math.sin(angle)))
                cross = f+(9.75 if rear else .25)
                c.mesh('drum_cap', oriented_profile(fan, .5, 'x', s*5, cross),
                       lunette=(s, rear, j))
        for x in (2.5, 7.5):
            doors = Voids(5.1)
            doors.rect(-2.2, 1.6, 5.1, 2.4, 'gallery passage')
            c.run('watch', 'z', f+5, s*x, 9, 5.1, 7.9, 1, doors)
        c.run('watch', 'z', f+5, s*7.75, 9, 7.9, 10.4, .5)
        # Return toward the field from the enclosed court, thirty equal rises.
        for i in range(30):
            z, y = f+12.3-.29*(i+1), .17*i
            if i:
                c.run('watch', 'x', s*9, z+.145, 2, 0, y, .29)
            c.member('drum_cap', s*9-1, s*9+1, y, y+.17, z, z+.29, ascent=s*(i+1))
        c.ashlar('watch', (s*9, 2.55, f+2.8), (2, 5.1, 1.6))
        c.rail((s*9.91, 5.1, f+2), (s*9.91, 5.1, f+3.6), end_post=False)
        c.rail((s*9.91, 5.1, f+3.6), (s*9.91, .17, f+12.15))
    for rear in (False, True):
        windows = Voids(5.1)
        for x in (-5, 0, 5):
            windows.arch(x, .83, 6 if rear else 5.1, 7.55, .33, f'harrow.{rear}.{x}', 'watch_arch')
        c.run('watch', 'x', 0, f+(.25 if not rear else 9.75), 16, 5.1, 10.4, .5, windows)
    # Cantilevered breastwork with open drops behind the continuous nose.
    for i in range(11):
        x = 1.5*(i-5)
        for j in range(5):
            rise = .08 if abs(x) < 2 else .3
            y = 4.85-rise*(5-j)
            c.member('drum_cap', x-.27, x+.27, y, y+rise, f-.34*(j+1), f, beak=(i,j))
        c.member('drum_cap', x-.27, x+.27, 4.85, 5.1, f-1.7, f)
    for i in range(10):
        x = 1.5*(i-4.5)
        c.member('drum_cap', x-.48, x+.48, 4.85, 5.1, f-1.1, f)
        c.member('drum_cap', x-.48, x+.48, 4.85, 5.1, f-1.7, f-1.37)
    c.run('watch', 'x', 0, f-1.54, 15.54, 5.1, 5.82, .32)
    c.crenellate('merlon', 'x', -7.77, 7.77, f-1.54, 5.82, .32)
    c.slab('paving', -8, 8, f, f+10, 10.4, 10.65)
    c.battlement(-8, 8, f, f+10, 10.65, .8, .95, .66)
    for p in c.placements[start:]:
        x, y, z = p.position
        p.position = x, y+.15, z


def clear(boxes, depth):
    f = -(depth or 42)/2-14
    free = [Bounds((-.85, .01, f-2), (.85, 2.3, f+14)),
            Bounds((-9.5, 5.11, f+2.2), (9.5, 7.28, f+3.4)),
            Bounds((-7.5, 5.11, f-1.03), (7.5, 7.2, f-.1)),
            Bounds((-.65, 5.11, f-1), (.65, 7.3, f+3)),
            Bounds((.6, 5.11, f+3), (1.8, 7.3, f+9))]
    for z in (4, 7):
        free.append(Bounds((-.4, 1, f+z+.02), (.4, 6, f+z+.48)))
    for i in range(10):
        x = 1.5*(i-4.5)
        free.append(Bounds((x-.4, 0, f-1.35), (x+.4, 6, f-1.12)))
    for s in (-1, 1):
        free.append(Bounds((s*5-.7, .01, f+1), (s*5+.7, 2.15, f+11)))
        for i in range(30):
            z, y = f+12.3-.29*(i+1), .17*(i+1)
            free.append(Bounds((s*9-.65, y+.01, z+.01), (s*9+.65, y+2.1, z+.28)))
    def raised(point):
        x, y, z = point
        return x, y+.15, z

    free = [Bounds(raised(box.low), raised(box.high)) for box in free]
    return not any(b.intersects(a) for b in boxes if b.low[2] < f+14 for a in free)


def intact(parts, depth):
    for tag, count in [('lower_ring', 58), ('upper_ring', 54), ('ascent', 60),
                       ('lunette', 60), ('beak', 55), ('slot_bridge', 2)]:
        seen = Counter(p.parameters[tag] for p in parts if tag in p.parameters and
                       (not tag.endswith('_ring') or p.parameters.get('keystone')))
        if len(seen) != count or set(seen.values()) != {2 if tag == 'slot_bridge' else 1}:
            return False
    return clear(map(Bounds.of, parts), depth)
