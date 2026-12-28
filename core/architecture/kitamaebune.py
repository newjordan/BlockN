"""Coastal shipwrights' yard. Y up; the ways descend toward -Z.

Station dimensions are in slip coordinates; the final shear grades the entire
assembly, preserving vertical piles and mating surfaces at every station.
"""
from .kigumi import block, wedged_bent


def floor_width(z):
    return 1.7 - 1.36*(abs(z)/16)**4


def breadth(z, y):
    return floor_width(z)*(1 + .4*(y-2))


def skin(a, b, low, high, inner, outer, side):
    """Ruled strake or futtock, offsets measured horizontally from mould line."""
    m = block(*sorted((side*inner, side*outer)), low, high, a, b)
    for v in m.vertices:
        v[0] += side*breadth(v[2], v[1])
    return m


def vessel():
    for z in range(-16,16):
        bottom = block(-1,1,1.72,2,z,z+1)
        for v in bottom.vertices:
            v[0] *= floor_width(v[2])+.11
        yield 'shiki', bottom
        for s in (-1,1):
            for j in range(12):
                yield ('wale' if j in (3,10) else 'strake'), skin(
                    z,z+1,2+j*.3,2.3+j*.3,0,.11,s)
            yield 'rail', skin(z,z+1,5.6,5.75,-.1,.16,s)
            for j in range(8):
                a = z+j/8
                yield 'screen', skin(a,a+.065,5.75,6.28,-.06,.06,s)
            yield 'caprail', skin(z,z+1,6.28,6.39,-.09,.09,s)
        # Transverse planks cut to the inner faces, leaving an open cargo hatch.
        for j in range(5):
            a = z+j*.2
            gap = 1.15 if -7<=z<-2 else (.24 if z in (0,1) else 0)
            for s in (-1,1):
                m = block(*sorted((s*gap,s*5)),5.25,5.36,a,a+.2)
                for v in m.vertices:
                    if abs(v[0])>4:
                        v[0] = s*breadth(v[2],v[1])
                yield 'board', m
    for z in range(-15,16):
        for s in (-1,1):
            yield 'rib', skin(z-.1,z+.1,2,5,-.18,0,s)
        m = block(-1,1,5,5.25,z-.1,z+.1)
        for v in m.vertices:
            v[0] *= breadth(v[2],v[1])
        if z!=1:
            yield 'beam', m
    for s in (-1,1):
        yield 'coaming', block(*sorted((s*1.15,s*1.29)),5.36,5.7,-7,-2)
        a,b = sorted((16*s,16.22*s))
        end = block(-1,1,1.72,6.4,a,b)
        for v in end.vertices:
            v[0] *= breadth(16,max(2,v[1]))+.11
        yield 'stem', end
    yield 'step', block(-.65,.65,2,2.36,.5,1.5)
    yield 'mast', block(-.24,.24,2.36,18,.76,1.24)
    yield 'yard', block(-6,6,16.7,16.98,.45,.76)
    for i in range(-14,14):
        yield 'canvas', block(.38*i,.38*(i+1),15.92,16.7,.48,.73)
        yield 'lash', block(.38*i,.38*i+.04,15.9,17,.44,.75)
    # Raised stern shelter with slatted sides.
    for s in (-1,1):
        for i in range(33):
            yield 'slat', block(s*1.58-.06,s*1.58+.06,5.36,7.5,9+i*.14,9.08+i*.14)
        yield 'lintel', block(s*1.58-.1,s*1.58+.1,7.5,7.68,8.7,13.9)
    for i in range(40):
        yield 'hood', block(-1.92,1.92,7.68,7.8,8.6+i*.14,8.74+i*.14)


def slip():
    for z in range(-28,19):
        yield 'sleeper', block(-3,3,0,.32,z-.27,z+.27)
        for s in (-1,1):
            yield 'ishi', block(2*s-.48,2*s+.48,-1,.0,z-.45,z+.45)
    for s in (-1,1):
        x = 2*s
        for a,b in ((-28.25,-1),(-1,1),(1,18.25)):
            yield 'way', block(x-.32,x+.32,.32,.7,a,b)
            yield 'runner', block(x-.24,x+.24,.7,1,max(-15,a),min(15,b))
    for z in range(-14,15,2):
        yield 'bearer', block(-3,3,1,1.4,z-.2,z+.2)
        yield 'keelbed', block(-.65,.65,1.4,1.72,z-.2,z+.2)
        for s in (-1,1):
            # Upright shores with a scribed bevel against the garboard.
            for low,high in ((1.4,2),(2,3.2)):
                part = block(*sorted((s*.1,s*2.96)),low,high,z-.18,z+.18)
                for v in part.vertices:
                    if abs(v[0])<1:
                        v[0] = s*(breadth(v[2],max(2,v[1]))+.11)
                yield 'shore', part


def galleries():
    for side in (-1,1):
        x = side*8
        for z in range(-18,19,2):
            for role,m in wedged_bent(2.8,z,0,9):
                yield role,m.apply_translation([x,0,0])
            for u in (x-2.8,x+2.8):
                yield 'ishi', block(u-.5,u+.5,-1,0,z-.5,z+.5)
            yield 'joist', block(x-2.6,x+2.6,4.6,4.88,z-.15,z+.15)
        for u in (x-2.45,x+2.45):
            yield 'ledger', block(u-.15,u+.15,4.26,4.6,-18.6,18.6)
            for z in range(-18,19,2):
                yield 'prop', block(u-.13,u+.13,0,4.26,z-.14,z+.14)
        for i in range(184):
            z = -18.4+i*.2
            yield 'board', block(x-2.6,x+2.6,4.88,5,z,z+.2)
        for u in (x-2.8,x+2.8):
            yield 'plate', block(u-.2,u+.2,9,9.3,-19,19)
        for s in (-1,1):
            for i in range(57):
                z = -19+(2*i+1)/3
                r = block(*sorted((0,s*3.52)),0,.24,z-.09,z+.09)
                r.vertices[:,1] += 9.3+.48*(3-abs(r.vertices[:,0]))
                yield 'taruki', r.apply_translation([x,0,0])
            for i in range(114):
                z = -19+i/3
                for j in range(11):
                    m = block(*sorted((s*j*.32,s*(j+1)*.32)),0,.13,z,z+1/3)
                    m.vertices[:,1] += 9.54+.48*(3-abs(m.vertices[:,0]))
                    yield 'kawara', m.apply_translation([x,0,0])


def members():
    for group in (slip, vessel, galleries):
        for role,m in group():
            m.vertices[:,1] += .08*m.vertices[:,2]
            yield role,m
