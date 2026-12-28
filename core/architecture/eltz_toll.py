"""The Pfennig House: a speculative bonded treasury on the west end of Bread Quay."""
from collections import Counter
from .grammar import Bounds, paved_below
from .historic import Voids


def treasury(c, X, Y, N, roof):
    def H(y):
        return Y(y-8.8)

    def bed(role, x, z, w, d, low, top, **tags):
        c.slab(role, X(x-w/2), X(x+w/2), N(-z-d/2), N(-z+d/2), H(low), H(top), **tags)

    def wall(x, z, w, d, low, top, arches=(), axis='x', role='hall'):
        holes = Voids(H(low))
        along, cross, length, thick, scale = ((X(x), N(-z), X(w), N(d), X) if axis == 'x'
                                               else (N(-z), X(x), N(d), X(w), N))
        for offset, radius, sill, spring, ring, key, stone in arches:
            holes.arch(scale(offset), min(scale(radius), H(radius)), H(sill), H(spring),
                       min(scale(ring), H(ring)), key, stone)
        c.run(role, axis, along, cross, length, H(low), H(top), thick, holes, toll=True)

    def hoop(i, radius, low, ring, name):
        return [(0, radius, low, low+.05, ring, f'{name}:{i}', 'firebrick' if i%4 == 0 else 'limestone')]

    bed('basalt', -21, 45.5, 22, 17, 0, .7)
    # Through street; four independently keyed entries on its uphill bank.
    wall(-21, 37.5, 22, 1, .7, 4, [(3*i,.38,1.6,2.9,.22,f'loop:{i}','dress') for i in range(-3,4)])
    wall(-21, 40.5, 22, 1, .7, 4, [(x,.85,.7,2.8,.26,f'lock:{i}','firebrick')
                                  for i,x in enumerate((-9,-3.75,3.75,9))])
    for i in range(32):
        wall(-32+(i+.5)*22/32, 39, 22/32, 4, 4, 6.7, hoop(i,1,4,.42,'toll'), 'z')
    bed('pavement', -21, 45.5, 16, 17, 6.7, 7)
    wall(-21, 53.5, 16, 1, .7, 6.7)
    wall(-21, 47, 1, 12, .7, 3, axis='z')
    for s in (-1,1):
        x = -21+3.75*s
        wall(-21+7.5*s,47,1,12,.7,3,axis='z')
        for i in range(16):
            wall(x,41.375+.75*i,7.5,.75,3,6.7,hoop(i,3.25,3,.4,f'specie:{s}'))
        wall(-21+7.75*s,47,.5,12,3,6.7,axis='z')
        # Iron-bound stone coffers facing the central inspection aisle.
        for j in range(4):
            z = 43+2.7*j
            for side in (-1,1):
                a = x+2.35*side
                bed('basalt',a,z,1.1,1.8,.7,1.33)
                bed('dress',a,z,1.2,1.9,1.33,1.49)
                for dz in (-.56,.56):
                    bed('light',a,z+dz,1.22,.12,1.49,1.55)

        # Full-depth mural flights, landing on the rear cross aisle.
        a = -21+9*s
        wall(a+s*1.5,47,1,12,.7,11,[(4-2*j,.36,2.5+1.22*j,3.5+1.22*j,.2,
                                      f'slit:{s}:{j}','dress') for j in range(5)], 'z')
        wall(a+.5*s,53.5,3,1,.7,11)
        for dx in (-.5,.5,1.5):
            wall(a+dx*s,39,1,4,6.7,11,axis='z')
        for i in range(35):
            z, y = 41.14+.28*i, .88+.18*i
            if i:
                wall(a,z,2,.28,.7,y-.18,role='curtain')
            c.member('stair',X(a-1),X(a+1),H(y-.18),H(y),N(-z-.14),N(-z+.14),mint_step=(s,i))
        for dx in (-.5,.5):
            wall(a+dx,51.9,1,2.2,.7,6.7,axis='z')
        bed('pavement',a,51.9,2,2.2,6.7,7)
        bed('roof',a+.5*s,45.5,3,17,11,11.35)
        wall(-21+7.5*s,45.5,1,15,7,11.5,[(-6.4,.85,7,9.5,.24,f'landing:{s}','firebrick')], 'z')
        # Exchange benches with checkered reckoning boards.
        for j in range(3):
            z = 40.5+3.6*j
            for dz in (-.95,.95):
                wall(x,z+dz,1,.48,7,7.86,role='dress')
            bed('firebrick',x,z,1.4,2.8,7.86,8)
            for k in range(32):
                bed('limestone' if (k+k//4)%2 else 'basalt',x+.32*(k%4-1.5),z+.32*(k//4-3.5),.32,.32,8,8.06)
    for i in range(20):
        wall(-21,38.375+.75*i,16,.75,11.5,19.2,hoop(i,7,11.5,.6,'exchange'))
    for z in (37.5,53.5):
        wall(-21,z,16,1,7,19.2,[(2.5*i,.83,7 if z==53.5 and not i else 8,15.8-abs(i)*1.9,.32,f'mint:{z}:{i}','firebrick')
                                 for i in range(-2,3)])
    roof(-29,-13,-54,-37,19.2-8.8,28-8.8,axis='z',hip=.23)


def intact(parts):
    keys = [f'loop:{i}' for i in range(-3,4)] + [f'lock:{i}' for i in range(4)]
    for name,n in [('toll',32),('exchange',20),('specie:-1',16),('specie:1',16)]:
        keys.extend(f'{name}:{i}' for i in range(n))
    for s in (-1,1):
        keys.append(f'landing:{s}')
        keys.extend(f'slit:{s}:{i}' for i in range(5))
    keys.extend(f'mint:{z}:{i}' for z in (37.5,53.5) for i in range(-2,3))
    actual = Counter(p.parameters['opening_id'] for p in parts if p.parameters.get('toll') and p.parameters.get('keystone'))
    steps = Counter(tuple(p.parameters['mint_step']) for p in parts if 'mint_step' in p.parameters)
    return actual == Counter(keys) and steps == Counter((s,i) for s in (-1,1) for i in range(35))


def faults(boxes):
    boxes = [b for b in boxes if b.high[2] > 36 and b.low[0] < 0]
    lanes = [('street',-32,-1,38.5,39.5,.7), ('quay',-2,-1,36.6,39.5,.7),
             ('exchange',-21.5,-20.5,38.2,52.4,7), ('cross',-30.5,-11.5,51.4,52.4,7)]
    for s in (-1,1):
        x, a = -21+3.75*s, -21+9*s
        lanes.extend([('specie',x-.5,x+.5,39,52.8,.7),('entry',a-.5,a+.5,39,41,.7),
                      ('turn',a-.5,a+.5,50.8,52.4,7)])
        for i in range(35):
            z = 41+.28*i
            lanes.append((f'step:{s}:{i}',a-.5,a+.5,z,z+.28,.88+.18*i))
    for name,l,r,f,b,y in lanes:
        lane = Bounds((l,y,f),(r,y+2.1,b))
        if not paved_below(lane, boxes) or any(lane.intersects(box) for box in boxes):
            yield name
