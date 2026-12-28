"""Snow-road relay station. Local street edge is -X; frame pitch 3 m."""
from .kigumi import block, wedged_bent


def pitched(a,b,y,t,z,w,slope):
    m = block(a,b,y,y+t,z-w/2,z+w/2)
    m.vertices[:,1] += (m.vertices[:,0]-a)*slope
    return m


def arcade():
    for z in range(-30,31,3):
        yield 'ishi', block(-7.3,-6.7,0,.26,z-.3,z+.3)
        yield 'pillar', block(-7.15,-6.85,.26,2.65,z-.15,z+.15)
        yield 'shoe', block(-4.48,-4.2,2.64,2.95,z-.15,z+.15)
        if z==-30:
            continue
        yield 'plate', block(-7.16,-6.84,2.65,2.95,z-3,z)
        yield 'ledger', block(-4.48,-4.2,2.95,3.23,z-3,z)
        for j in range(10):
            u = z-3+(j+.5)*.3
            yield 'walk', block(-6.85,-4.2,0,.14,u-.15,u+.15)
            # Flat seats beneath the inclined rafter at the two plate centre lines.
            for x,y in ((-7,2.95),(-4.34,3.23)):
                seat = block(x-.1,x+.1,y,y+.05,u-.05,u+.05)
                top = seat.vertices[:,1]>y
                seat.vertices[top,1] += (seat.vertices[top,0]-x)/9.5
                yield "packer", seat
            yield 'rafter', pitched(-7.8,-4.2,3-.8/9.5,.16,u,.1,1/9.5)
            yield 'shingle', pitched(-7.8,-4.2,3.16-.8/9.5,.06,u,.3,1/9.5)
            yield 'snow', pitched(-7.8,-4.2,3.22-.8/9.5,.11,u,.3,1/9.5)


def stair(z):
    for i in range(20):
        x = 3.675-(i+1)*.28875
        yield 'tread', block(x,x+.28875,0,(i+1)*.2,z-2,z-.5)


def row(inn):
    yield from arcade()
    h = 7.6 if inn else 3.6
    for z in range(-30,31,3):
        for x in (-4,4):
            yield 'ishi', block(x-.33,x+.33,0,.3,z-.33,z+.33)
        yield from wedged_bent(4,z,.3,3.6)
        if inn:
            yield 'summer', block(-4.2,4.2,3.6,3.9,z-.18,z+.18)
            yield from wedged_bent(4,z,4,h)
        yield 'cap', block(-4.2,4.2,h,h+.32,z-.2,z+.2)
        yield 'king', block(-.15,.15,h+.32,h+2.72,z-.15,z+.15)
        if not inn:
            for i in range(8):
                yield 'divider', block(-3.8,3.8,i*.22,i*.22+.21,z-.06,z+.06)
        if z==-30:
            continue
        for x in (-4,0,4):
            y = h+.32+(2.4 if not x else 0)
            plate = block(x-.16,x+.16,y,y+.24,z-3,z)
            top = plate.vertices[:,1]>y
            if x:
                plate.vertices[top,1] -= .6*(abs(plate.vertices[top,0])-4)
            else:
                # Split the ridge at the apex for two distinct bevels.
                for a,b in ((-.16,0),(0,.16)):
                    half = block(a,b,y,y+.24,z-3,z)
                    mask = half.vertices[:,1]>y
                    half.vertices[mask,1] -= .6*abs(half.vertices[mask,0])
                    yield 'ridge', half
                continue
            yield 'purlin', plate
        for j in range(12):
            u = z-3+(j+.5)/4
            for s in (-1,1):
                a,b = sorted((0,s*5))
                for role,t,d,w in [('taruki',0,.18,.11),('bark',.18,.09,.25),('snow',.27,.17,.25)]:
                    yield role,pitched(a,b,h+2.96-.6*abs(a)+t,d,u,w,-s*.6)
        for level in range(1+int(inn)):
            for j in range(13):
                u = z-2.8+j*.2
                yield 'siding', block(3.94,4.06,4*level,4*level+3.6,u,u+.2)
        if not inn:
            yield 'feed', block(3,3.94,.65,.75,z-2.8,z-.2)
            for x in (3,3.84):
                yield 'lip', block(x,x+.1,.75,1,z-2.8,z-.2)
                for u in (z-2.6,z-.4):
                    yield 'leg', block(x,x+.1,0,.65,u-.08,u+.08)
            continue
        opening = z in (-24,27)
        if opening:
            yield from stair(z)
        for j in range(32):
            x = -4.2+j*.2625
            if opening and 8 <= j <= 29:
                continue
            yield 'board', block(x,x+.2625,3.9,4,z-3,z)
        yield 'rail', block(-4.07,-3.93,5,5.12,z-2.8,z-.2)
        for j in range(12):
            u = z-2.71+j*.22
            yield 'baluster', block(-4.04,-3.96,4,5,u-.03,u+.03)
        if not opening:
            yield 'partition', block(-2.2,3.8,4,6.58,z-.04,z+.04)
            yield 'paper', block(-2.22,-2.18,4,6.58,z-1.92,z-.04)
            for j in range(10):
                u = z-1.89+j*.2
                yield 'lattice', block(-2.27,-2.22,4,6.58,u-.02,u+.02)
            for j in range(7):
                yield 'lattice', block(-2.31,-2.27,4+j*.4,4.06+j*.4,z-1.92,z-.04)
            for j in range(6):
                x = -2.1+j*.94
                yield 'mat', block(x,x+.92,4,4.05,z-2.2,z-.32)


def members():
    yield 'road', block(-18,18,-.35,0,-33,33)
    for inn in (False,True):
        for role,m in row(inn):
            if not inn:
                m.vertices[:,::2] *= -1
            yield role,m.apply_translation([11 if inn else -11,0,0])
