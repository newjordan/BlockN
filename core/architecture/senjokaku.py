"""Senjōkaku-inspired open votive hall, not a survey. Metres, Y up."""
from core.architectural_geometry import extrude_profile
from .butai import pierced, keys
from .kigumi import block, sori

X = tuple(2.45*i for i in range(-10,11))
Z = tuple(2.65*i for i in range(-8,9))


def comb(stations, lower):
    """One continuous rail; alternate the waste face by turning stock over."""
    end = stations[-1]+.4
    edge = [(-end,.4)]
    for c in stations:
        edge.extend([(c-.12,.4),(c-.12,.2),(c+.12,.2),(c+.12,.4)])
    m = extrude_profile([(-end,0),*edge,(end,.4),(end,0)],.24)
    if not lower:
        m.vertices[:] = m.vertices*[1,-1,-1]+[0,.4,0]
    else:
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
    return m


def ceiling():
    across, along = comb(X,False), comb(Z,True)
    for z in Z:
        yield 'crosscomb',across.copy().apply_translation([0,10.6,z])
    for x in X:
        yield 'spine',along.copy().apply_translation([x,10.6,0])
    for x in X[:-1]:
        for z in Z[:-1]:
            yield 'lacquer',block(x,x+2.45,11,11.12,z,z+2.65)
            for i in range(2):
                a,b = x+.12+i*2.11,z+.12+i*2.31
                yield 'gilt',block(a,a+.1,10.9,11,z+.12,z+2.53)
                yield 'gilt',block(x+.22,x+2.23,10.9,11,b,b+.1)
            yield 'boss',block(x+.99,x+1.46,10.86,11,z+1.09,z+1.56)


def ema(x,z):
    # Sun over three peaks, in relief on the seaward face.
    for s in (-1,1):
        u = x+s*1.9
        yield 'cord',block(u-.035,u+.035,8.8,10,z-.035,z+.035)
        yield 'frame',block(x-2.6,x+2.6,7.6+s*1.1-.1,7.6+s*1.1+.1,z-.14,z+.14)
        u = x+s*2.5
        yield 'frame',block(u-.1,u+.1,6.6,8.6,z-.14,z+.14)
    yield 'silk',block(x-2.4,x+2.4,6.6,8.6,z-.05,z+.05)
    for i in range(-1,2):
        u = x+1.6*i
        yield 'peak',extrude_profile([(u-.8,6.6),(u+.8,6.6),(u,8.23-.61*abs(i))],.04).apply_translation([0,0,z-.07])
    yield 'sun',block(x+.83,x+1.42,7.89,8.48,z-.09,z-.05)


def terrace():
    for j,z in enumerate(reversed(Z[::2])):
        grade = -3-1.85*j
        yield 'bench',block(-29,29,-19,grade,z-2.65,z+2.65)
        slots = []
        for k in range(j+1):
            y = -2.52-1.85*k
            slots.extend([(y,1),(y+.5,0)])
            yield 'cross',block(-25,25,y,y+.3,z-.1,z+.1)
        for x in X[::2]:
            yield 'shoe',block(x-.6,x+.6,grade,grade+.32,z-.6,z+.6)
            yield 'mast',pierced(x,z,grade+.32,-1.1,sorted(slots))
            for h,axis in slots:
                yield from keys(x,h,z,axis)
            yield 'long',block(x-.1,x+.1,y+.5,y+.8,-21.7,z+.5)
        yield 'beam',block(-26,26,-1.1,-.5,z-.35,z+.35)
        yield 'tie',block(-25,25,10,10.6,z-.28,z+.28)
        for x in X[::4]:
            yield 'column',block(x-.34,x+.34,0,10,z-.34,z+.34)
        for x in X[2::4]:
            yield from ema(x,z)
    for i in range(-51,52):
        x = .5*i
        yield 'joist',block(x-.11,x+.11,-.5,-.14,-23,23)
    for i in range(115):
        z = -23+.4*i
        yield 'board',block(-26,26,-.14,0,z,z+.4)
    for i in range(15):
        yield 'approach',block(-4,4,-3,-.2*i,23+.4*i,23.4+.4*i)
    yield 'bench',block(-29,29,-19,-3,23.85,31)
    for u in X[::4][:-1]:
        for w in Z[::2][:-1]:
            for i in range(5):
                for j in range(5):
                    x,z = u+.4+1.8*i,w+.4+.9*j
                    yield 'tatami',block(x,x+1.8,0,.06,z+.034,z+.866)
                    for a in (z,z+.866):
                        yield 'heri',block(x,x+1.8,0,.06,a,a+.034)


def roof():
    yield from sori(29,26,16,8,12,rows=18)
    for z in Z[::2]:
        t = (26-abs(z))/16
        h = 11.82+8*(.48*t+.52*t*t) if t<=1 else 27.82-.8*abs(z)
        for x in X[::2]:
            if abs(x)>max(13,29-16*t):
                continue
            yield 'king',block(x-.28,x+.28,11.12,h-.46,z-.28,z+.28)
        span = max(13,29-16*t)
        yield 'purlin',block(-span,span,h-.46,h,z-.22,z+.22)
    # Short ends under the hip fans, between the transverse trusses.
    for s in (-1,1):
        for x in (14.7,19.6,24.5):
            t = (29-x)/16
            h = 11.82+8*(.48*t+.52*t*t)
            for z in Z[::2]:
                if abs(z)<x-3:
                    yield 'queen',block(s*x-.25,s*x+.25,11.12,h-.42,z-.25,z+.25)
            yield 'return',block(s*x-.2,s*x+.2,h-.42,h,3-x,x-3)
        for i in range(-22,23):
            x = i*.6
            m = block(x-.08,x+.08,27.82,28,*sorted((0,s*10)))
            m.vertices[:,1] -= .8*abs(m.vertices[:,2])
            yield 'blade',m
    for s in (-1,1):
        g = extrude_profile([(-10,20),(10,20),(0,28)],.18)
        g.vertices[:] = g.vertices[:,[2,1,0]]*[-1,1,1]+[12.8*s,0,0]
        yield 'gable',g
        for i in range(64):
            for j in range(20):
                m = block(-14+i*.4375,-14+(i+1)*.4375,28,28.16,*sorted((s*j*.5,s*(j+1)*.5)))
                m.vertices[:,1] -= .8*abs(m.vertices[:,2])
                yield 'kawara',m
    yield 'ridge',block(-14.4,14.4,28.16,28.8,-.32,.32)


def members():
    yield from terrace()
    yield from ceiling()
    yield from roof()
