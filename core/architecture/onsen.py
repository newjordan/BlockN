"""Mountain yuya study, metres Y up. Spring supply at the north (-Z) headwall."""
from .kigumi import block
from .tatara import bent, roof


BAYS = (-12,-4,4,12)


def bath():
    # Flush rim; the three submerged steps rise toward the centre aisle (-X).
    for i in range(25):
        x = -2.5+i*.2
        yield 'sole', block(x,x+.2,0,.16,-3,3)
    for i in range(5):
        h = .16+.208*i
        for s in (-1,1):
            yield 'hinoki', block(s*2.42-.08,s*2.42+.08,h,h+.208,-3,3)
            yield 'hinoki', block(-2.34,2.34,h,h+.208,s*2.92-.08,s*2.92+.08)
    for j in range(3):
        x = -2.34+.34*j
        h = .94-.26*j
        yield 'tread', block(x,x+.34,.16,h,-1,1)
        yield 'spring', block(x,x+.34,h,1.07,-1,1)
    for z in (-1.92,1.92):
        yield 'spring', block(-2.34,-1.32,.16,1.07,z-.92,z+.92)
    yield 'spring', block(-1.32,2.34,.16,1.07,-2.84,2.84)


def conduit():
    """Two bed leaves with removable centre infills; four open sluices."""
    def fall(z):
        return 4.2-.04*z

    def graded(x0,x1,y0,y1,a,b):
        m = block(x0,x1,y0,y1,a,b)
        m.vertices[:,1] += fall(m.vertices[:,2])
        return m

    for z in range(-16,17,8):
        for x in (-.36,.36):
            yield 'fork', block(x-.09,x+.09,1.2,fall(z)-.24,z-.1,z+.1)
            cap = block(x-.09,x+.09,-.24,0,z-.1,z+.1)
            top = cap.vertices[:,1]>-.1
            cap.vertices[:,1] += fall(z)
            cap.vertices[top,1] -= .04*(cap.vertices[top,2]-z)
            yield 'packer', cap
        yield 'saddle', graded(-.59,.59,0,.16,z-.13,z+.13)
    for z in BAYS:
        a,b = z-4,z+4
        for s in (-1,1):
            yield 'bed', graded(*sorted((s*.08,s*.36)),.16,.28,a,b)
            yield 'cheek', graded(*sorted((s*.36,s*.46)),.16,.65,a,b)
        yield 'infill', graded(-.08,.08,.16,.28,a,z-.1)
        yield 'infill', graded(-.08,.08,.16,.28,z+.1,b)
    yield 'stop', graded(-.46,.46,.16,.65,16,16.1)


def platform():
    for a,b in [(-9.5,-7.5),(-2.5,2.5),(7.5,9.5)]:
        for z in range(-18,18,3):
            for x in (a+.1,(a+b)/2,b-.1):
                yield 'sleeper', block(x-.1,x+.1,0,1.08,z,z+3)
            for i in range(15):
                u = z+.2*i
                yield 'board', block(a,b,1.08,1.2,u,u+.2)
    for s in (-1,1):
        x = s*5
        for z in BAYS:
            for role,m in bath():
                if s<0:
                    m.apply_transform([[-1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
                yield role,m.apply_translation([x,0,z])
        for a,b in [(-18,-15),(-9,-7),(-1,1),(7,9),(15,18)]:
            for j in range(5):
                yield 'sleeper', block(x-2.5,x+2.5,0,1.08,a+j*(b-a)/5,a+(j+.5)*(b-a)/5)
            for j in range(25):
                u = x-2.5+.2*j
                yield 'board', block(u,u+.2,1.08,1.2,a,b)
        for role,m in conduit():
            yield role,m.apply_translation([s*6.65,0,0])


def members():
    yield 'ishi', block(-12,12,-.4,0,-21,21)
    yield from platform()
    for i in range(6):
        yield 'tread', block(-2.5,2.5,0,.2*(6-i),18+i*.4,18.4+i*.4)
    for z in range(-18,19,3):
        yield from bent(z)
        if z==-18:
            continue
        for s in (-1,1):
            x = s*10
            a,b = z-2.8,z-.2
            yield 'sill', block(x-.12,x+.12,0,2.6,a,b)
            yield 'paper', block(x-.03,x+.03,2.6,6.9,a,b)
            for i in range(13):
                u = a+.1+i*.2
                yield 'lattice', block(x+s*.06-.03,x+s*.06+.03,2.6,6.9,u-.03,u+.03)
            for i in range(9):
                h = 12.6+i*.22
                blade = block(s*1.8-.19,s*1.8+.19,h,h+.06,a,b)
                blade.vertices[:,1] -= .45*(s*blade.vertices[:,0]-1.8)
                yield 'louvre', blade
    yield from roof(2,12,13.72,19)
    yield from roof(0,4,16.62,20)
    yield 'ridge', block(-.18,.18,17.14,17.46,-20,20)
