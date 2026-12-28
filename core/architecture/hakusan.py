"""Hakusan-inspired ascent: three summits linked by sliding-ari stairs. Y up, m."""
from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori, wedged_bent


def across(profile, width):
    m = extrude_profile(profile, width)
    m.vertices[:] = m.vertices[:, [2,1,0]] * [-1,1,1]
    return m


def flight():
    """One four-metre bay. Slide full-width flared ribs through three open cheeks."""
    edge = [(0,.08),(.14,.08),(.10,0),(.30,0),(.26,.08),(.4,.08)]
    top = [(z+.4*i,y+.2*i) for i in range(10) for z,y in edge]
    beam = across(top+[(4,1.5),(0,-.5)],.32)
    for x in (-2,0,2):
        yield 'stringer',beam.copy().apply_translation([x,0,0])
    step = across(edge+[(.4,.2),(0,.2)],5)
    for i in range(10):
        yield 'tread',step.copy().apply_translation([0,.2*i,.4*i])


def ascent():
    for i in range(6):
        for role,m in flight():
            yield role,m.apply_translation([0,2*i,4*i])
        for s in (-1,1):
            x = 2.62*s
            for j in range(5):
                z = 4*i+.8*j+.2
                yield 'picket',block(x-.07,x+.07,z*.5-.35,z*.5+1.15,z-.07,z+.07)
            for y in (-.34,1.15):
                rail = block(x-.12,x+.12,y,y+.15,4*i,4*i+4)
                rail.vertices[:,1] += rail.vertices[:,2]*.5
                yield 'rail',rail
    for i in range(7):
        z = 4*i
        cap = block(-2.85,2.85,-.94,-.5,z-.22,z+.22)
        cap.vertices[:,1] += cap.vertices[:,2]*.5
        yield 'bent',cap
        for x in (-2,2):
            post = block(x-.18,x+.18,-2.5,2*i-.94,z-.18,z+.18)
            v = post.vertices
            v[v[:,1]>-2,1] += .5*(v[v[:,1]>-2,2]-z)
            yield 'pier',post
        if i<6:
            for s in (-1,1):
                m = block(-1.82,1.82,-2.4,-2.16,z+.10*s-.05,z+.10*s+.05)
                m.vertices[:,1] += (1+s*m.vertices[:,0]/1.82)*(.52+i)
                yield 'brace',m


def summit(level):
    w = 12+4*level
    yield 'ishi',block(-w-1,w+1,-2.5,-2,-8,8)
    for i in range(64):
        yield 'board',block(-w,w,-.2,0,-8+i*.25,-7.75+i*.25)
    for x in range(2-w,w,4):
        yield 'sleeper',block(x-.23,x+.23,-.72,-.2,-8,8)
        for z in (-6,-2,2,6):
            yield 'pile',block(x-.3,x+.3,-2,-.72,z-.3,z+.3)
    for k in range(level+1):
        a,b,h = w-2-2*k,6-2*k,8*k
        for s in (-1,1):
            z = s*b
            yield 'plate',block(-a-.6,a+.6,h+7.8,h+8,z-.3,z+.3)
            if k:
                yield 'lintel',block(-4,4,7.52,8,z-.24,z+.24)
            for x in range(-a,a+1,2):
                if abs(x)<4 and not k:
                    continue
                yield 'post',block(x-.23,x+.23,8 if k and abs(x)<4 else 0,h+6,z-.23,z+.23)
                yield from mitesaki(x,h+6,z,s)
            for i in range(-a,a):
                if not k and -4<=i<4:
                    continue
                yield 'paper',block(i,i+1,h,h+5.9,z-.06,z+.06)
                for j in range(4):
                    x = i+.25*j
                    yield 'renji',block(x,x+.05,h,h+5.9,z-.13,z+.13)
            for z0 in range(-b,b):
                yield 'panel',block(s*a-.1,s*a+.1,h,h+6,z0,z0+1)
        for x in range(-a,a+1,2):
            yield 'tie',block(x-.14,x+.14,h+8,h+8.3,-b,b)
            if k==level:
                yield 'king',block(x-.12,x+.12,h+8.3,h+14.3,-.12,.12)
        run = b+2.94 if k==level else 4
        rise = 6 if k==level else 3
        yield from sori(a+4,b+3,run,rise,h+8.3,rows=14)
    yield 'ridge',block(-a-4+run-.4,a+4-run+.4,h+14.3,h+15,-.38,.38)
    for z in (-4,0,4):
        yield from wedged_bent(3,z,0,8)


def members():
    for i in range(3):
        z = 40*i-40
        for role,m in summit(i):
            yield role,m.apply_translation([0,12*i,z])
        yield 'rock',block(-13-4*i,13+4*i,-4,12*i-2.5,z-8,z+8)
        if i<2:
            yield 'rock',block(-4,4,-4,12*i-2.5,z+8,z+32)
            for role,m in ascent():
                yield role,m.apply_translation([0,12*i,z+8])
