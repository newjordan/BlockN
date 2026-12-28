"""Great shipwright hall, twin drained slips opening south. Y up, metres."""
from .garan import place
from .kigumi import block, sori, tokyo
from .uto import bored


def cradle():
    """Opposed folding wedges through paired square windows under the keel."""
    yield 'sleeper',block(-2,2,0,.3,-.8,.8)
    yield 'bed',block(-.7,.7,.3,.6,-.55,.55)
    for s in (-1,1):
        a,b = sorted((s*.7,s*1.2))
        frame = bored(-.065,.065,-.07,.08,a,b,0)
        x,y,z = frame.vertices.copy().T
        frame.vertices[:] = list(zip(z,1+10*y,-10*x))
        yield 'jaw',frame
        wedge = block(-1.65,1.65,.6,1.4,-.4,.4)
        face = wedge.vertices[:,1] == (1.4 if s<0 else .6)
        wedge.vertices[face,1] = 1+.15*wedge.vertices[face,0]
        yield 'upper' if s>0 else 'lower',wedge


def breadth(y,z):
    # Narrow forefoot and flared bow, broader transom aft.
    t = (y-2)/6
    return .58+(1.7+6*t-2.75*t*t)*(1-(.93 if z<0 else .68)*(z/24)**2)


def strake(side,a,b,c,d,inner,outer):
    m = block(inner,outer,a,b,c,d)
    for v in m.vertices:
        v[0] += breadth(v[1],v[2])
    if side<0:
        m.apply_scale([-1,1,1])
    return m


def slip(planked):
    for z in range(-28,28):
        yield 'board',block(-7,7,-.35,0,z,z+1)
    for s in (-1,1):
        for i in range(12):
            yield 'lining',block(7.25*s-.25,7.25*s+.25,-.35+i*.45,.1+i*.45,-28,28)
    for z in range(-22,23,2):
        yield from place(cradle(),0,z)
    yield 'keel',block(-.52,.52,1.4,2,-24,24)
    for z in range(-24,24):
        foot = block(-1,1,2,2.24,z+.36,z+.64)
        for v in foot.vertices:
            v[0] *= breadth(v[1],v[2])-.24
        yield 'floor',foot
        for s in (-1,1):
            for i in range(12):
                h = 2+i*.5
                yield 'rib',strake(s,h,h+.5,z+.36,z+.64,-.24,0)
                if planked or i<4:
                    yield 'hull',strake(s,h,h+.5,z,z+1,0,.13)
            yield 'wale',strake(s,8,8.25,z,z+1,-.3,.15)
    for z in (-24,24):
        yield 'stem',block(-.48,.48,1.4,9,min(z,1.02*z),max(z,1.02*z))
    # Removable stop logs across the sea gate.
    for i in range(9):
        yield 'gate',block(-7,7,i*.5,i*.5+.5,-28,-27.5)


def hall():
    for z in range(-28,29,4):
        yield 'tie',block(-22,22,15,15.85,z-.36,z+.36)
        for x in (-20,0,20):
            yield 'pillar',block(x-.52,x+.52,5.05,15,z-.52,z+.52)
            for s in (-1,1):
                if abs(x+4*s)>21:
                    continue
                knee = block(.52,4,10.75,11.35,-.27,.27)
                knee.vertices[:,1] += (knee.vertices[:,0]-.52)*3.65/3.48
                if s<0:
                    knee.apply_scale([-1,1,-1])
                yield 'brace',knee.apply_translation([x,0,z])
        for s in (-1,1):
            yield from tokyo(20*s,15.85,z,s)
            if abs(z)<=20:
                yield 'queen',block(14*s-.34,14*s+.34,15.85,23,z-.34,z+.34)
                yield from tokyo(14*s,23,z,s)
        if abs(z)<=20:
            yield 'collar',block(-15,15,23.64,24.25,z-.3,z+.3)
            # Hip ends descend beyond the sixteen-metre ridge.
            run = min(16.95,25-abs(z))
            def soffit(d):
                t = d/16.95
                return 24.62+9*(.48*t+.52*t*t)
            yield 'king',block(-.3,.3,24.25,soffit(run),z-.3,z+.3)
            for s in (-1,1):
                for j in range(10):
                    r = block(.3+j*1.37,.3+(j+1)*1.37,-.48,0,-.19,.19)
                    for v in r.vertices:
                        v[1] += soffit(min(run,17-v[0]))
                    if s<0:
                        r.apply_scale([-1,1,-1])
                    yield 'principal',r.apply_translation([0,0,z])
    for s in (-1,1):
        yield 'plate',block(20*s-.36,20*s+.36,16.49,17,-29,29)
        yield 'plate',block(14*s-.36,14*s+.36,24.25,24.72,-21,21)
        for i in range(-80,81):
            yield 'renji',block(14*s-.09,14*s+.09,21.5,23.64,i*.25-.045,i*.25+.045)
    yield from sori(24,32,10,4.5,17,14)
    yield from sori(17,25,16.95,9,24.8,20)
    yield 'ridge',block(-.42,.42,33.8,34.55,-8.7,8.7)


def members():
    yield 'water',block(-32,32,-1,3.5,-43,-28)
    yield 'ishi',block(-24,24,-1,-.35,-28,30)
    for a,b in [(-24,-17.5),(-2.5,2.5),(17.5,24)]:
        yield 'quay',block(a,b,-.35,5.05,-28,28)
    yield 'quay',block(-24,24,-.35,5.05,28,30)
    for s in (-1,1):
        yield from place(slip(s<0),10*s,0)
    yield from hall()
