"""Mountain canal: five 24 m clear-axis bays and two lift-gate towers. Y up."""
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, tokyo, _V


def scarf():
    """Hooked seam with opposed shoulders; two planks make a 12 m course."""
    seam = [(.8,0),(.8,.08),(.25,.08),(.25,.17),(-.25,.13),
            (-.25,.22),(-.8,.22),(-.8,.3)]
    yield 'heel',extrude_profile([(-6,0),*seam,(-6,.3)],.3)
    yield 'toe',extrude_profile([*seam,(6,.3),(6,0)],.3)


def trestle():
    yield 'ishi',block(-2,2,0,2,-5,5)
    for z in (-3,-1,1,3):
        for s in (-1,1):
            x = s*1.2
            yield 'pier',block(x-.35,x+.35,2,15,z-.35,z+.35)
            # Each raker lands on the underside of the fifth projecting arm.
            brace = block(x-.3,x+.3,8,17,z-.23,z+.23)
            brace.vertices[:,0] += s*(.65+5.4*_V)
            yield 'raker',brace
        for i in range(8):
            r = 2.2+1.4*i
            h = 15+.5*i
            yield 'arm',block(-r,r,h,h+.5,z-.3,z+.3)
    for y in (4,8,12,14.5):
        for x in (-.85,.45):
            yield 'tie',block(x,x+.4,y,y+.5,-4,4)
        for z in (-3,-1,1,3):
            yield 'strut',block(-.45,.45,y,y+.5,z-.24,z+.24)


def channel():
    for i in range(144):
        x = i-72
        yield 'sleeper',block(x+.3,x+.7,19,19.4,-4,4)
        for s in (-1,1):
            a,b = sorted((s*1.8,s*4))
            for j in range(4):
                u = x+.25*j
                yield 'board',block(u,u+.25,19.4,19.7,a,b)
            if -54<=x<54:
                z = s*3.8
                for j in range(5):
                    u = x+.2*j+.1
                    yield 'picket',block(u-.04,u+.04,19.7,20.8,z-.04,z+.04)
                yield 'rail',block(x,x+1,20.8,21,z-.1,z+.1)
    for x in range(-66,72,12):
        for j in range(12):
            for role,m in scarf():
                yield role,m.apply_translation([x,19.4,.3*j-1.65])
        for s in (-1,1):
            for j in range(5):
                for role,m in scarf():
                    yield role,m.apply_translation([x,19.7+.3*j,s*1.65])
    for a,b in [(-72,-60.45),(-59.55,59.55),(60.45,72)]:
        yield "water",block(a,b,19.7,20.4,-1.5,1.5)
    for x in (-60,60):
        for a,b,w in [(-.45,-.15,1.2),(-.15,.15,1.5),(.15,.45,1.2)]:
            yield "water",block(x+a,x+b,19.7,20.4,-w,w)


def tower():
    for s in (-1,1):
        z = s*1.35
        for x in (-.3,.3):
            yield 'guide',block(x-.15,x+.15,19.7,24.7,z-.15,z+.15)
        yield 'chain',block(-.06,.06,22.6,24.7,s*.95-.06,s*.95+.06)
    for j in range(6):
        yield 'gate',block(-.15,.15,20.8+.3*j,21.1+.3*j,-1.5,1.5)
    yield 'drum',block(-.45,.45,24.7,25.3,-2,2)
    for h,r,e in [(19.7,3.5,8),(26,2.5,6)]:
        for s in (-1,1):
            z = s*r
            for x in (-r,0,r):
                yield 'column',block(x-.25,x+.25,h,h+5,z-.25,z+.25)
                yield from tokyo(x,h+5,z,s)
            yield 'keta',block(-r-.5,r+.5,h+5.64,h+6,z-.5,z+.5)
            if h==26:
                for i in range(24):
                    x = (i-12)*.2
                    yield 'renji',block(x,x+.08,h,h+5,z-.34,z-.25)
        for j in range(32):
            x = (j-16)*.25
            yield 'loft',block(x,x+.25,h+6,h+6.3,-4,4)
        for s in (-1,1):
            for t in (-1,1):
                yield "king",block(s*3.45-.12,s*3.45+.12,h+6.3,h+7.3,t*3.45-.12,t*3.45+.12)
        yield from sori(e,e,e-3.5,2,h+5.3,rows=14)
        if h==26:
            yield from sori(3.5,3.5,3.3,1.8,h+7.3,rows=9)
            yield 'finial',block(-.21,.21,h+9.1,h+10.6,-.21,.21)


def members():
    for x in range(-60,61,24):
        for role,m in trestle():
            yield role,m.apply_translation([x,0,0])
    yield from channel()
    for x in (-60,60):
        for role,m in tower():
            yield role,m.apply_translation([x,0,0])
