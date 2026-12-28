"""Vietnamese-inspired covered market crossing. X along river crossing, Y up."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place, slope
from .kasuga import lantern
from .kigumi import block, sori, tokyo


def hanger():
    # Two continuous tie cheeks trap the post. The cotter bears on both
    # undersides; its sloping sole rides a matching ramp through the foot.
    for z in (-.48,.24):
        yield 'cheek',block(-10,10,-.8,0,z,z+.24)
    for s in (-1,1):
        yield 'tie',block(*sorted((s*.4,s*10)),-.8,0,-.24,.24)
        m = block(*sorted((s*.18,s*.4)),-1.18,-.8,-.24,.24)
        bottom = m.vertices[:,1]<-1
        m.vertices[bottom,1] += .15*m.vertices[bottom,2]
        yield 'fork',m
    yield 'king',block(-.4,.4,-.8,5,-.24,.24)
    for role,w,y,h,d in [('foot',.4,-1.5,-1.18,.24),('cotter',.18,-1.18,-.8,.85)]:
        m = block(-w,w,y,h,-d,d)
        ramp = np.isclose(m.vertices[:,1],-1.18)
        m.vertices[ramp,1] += m.vertices[ramp,2]*.15
        yield role,m


def truss():
    yield from hanger()
    def pitch(x,z):
        return (10-abs(x))*.44
    for s in (-1,1):
        a,b = sorted((s*.4,s*10))
        yield slope('dragon',a,b,-.24,.24,pitch,.68)
        for i in range(24):
            x = .4+i*.4
            l,r = sorted((s*x,s*(x+.4)))
            for z in (-.31,.24):
                yield slope('jade' if i%2 else 'gold',l,r,z,z+.07,pitch,.48)
            crest = block(l,r,.68,1,-.1,.1)
            top = crest.vertices[:,1]>.8
            crest.vertices[top,0] = .1*crest.vertices[top,0] + s*(.9*x+.3)
            crest.vertices[:,1] += pitch(crest.vertices[:,0],0)
            yield 'crest',crest
        for i in range(1,10):
            x = s*i
            yield 'web',strut(x,pitch)
    # Pierced jaw silhouette and swept horns at the apex.
    yield 'dragon',extrude_profile([(-.4,5),(.4,5),(.6,5.38),(1.4,5.45),(1.5,5.64),
        (.58,5.66),(.58,5.82),(1.58,5.86),(1.44,6.12),(.52,6.14),(.24,6.5),
        (-.18,6.5),(-1.22,6.96),(-.68,6.14),(-1.1,5.76),(-.42,5.85)],.52)
    for z in (-.34,.26):
        yield 'gold',block(-.05,.23,5.98,6.26,z,z+.08)


def strut(x,pitch):
    m = block(x-.11,x+.11,0,1,-.16,.16)
    m.vertices[:,1] *= pitch(m.vertices[:,0],0)
    return m


def market(x):
    for s in (-1,1):
        z = s*3.6
        for dx in (-1.6,1.6):
            yield 'post',block(x+dx-.14,x+dx+.14,0,4,z-.14,z+.14)
        yield 'rack',block(x-2,x+2,4,4.26,z-.18,z+.18)
        for dx in (-.8,.8):
            for role,m in place(lantern(),x+dx,z):
                yield role,m.apply_translation([0,1.05,0])
        for dx in (-1.25,1.25):
            yield 'leg',block(x+dx-.08,x+dx+.08,0,.86,z-.48,z+.48)
        yield 'counter',block(x-1.5,x+1.5,.86,1,z-.6,z+.6)
        for j in range(9):
            for k in range(3):
                u,v = x+(j-4)*.31,z+(k-1)*.34
                yield ('silk','jade','gold')[(j+k+x)%3],block(u-.14,u+.14,1,1.16+.05*k,v-.15,v+.15)
        def roof(u,v):
            return 6.26-.5*abs(v)
        for i in range(16):
            a = x-2+i*.25
            for j in range(10):
                c,d = sorted((s*j*.45,s*(j+1)*.45))
                yield slope('kawara',a,a+.25,c,d,roof,.12)
            if i%2==0:
                yield slope('taruki',a,a+.12,*sorted((0,s*4.5)),lambda u,v: roof(u,v)-.2,.2)


def shrine():
    for i,(a,run,rise) in enumerate([(10,4,3),(7,3,2.9),(5,4.95,4)]):
        y = 7+i*4
        r = (8,5,3)[i]
        for z in (-r*.5,r*.5):
            for x in (-r,0,r):
                yield 'post',block(x-.22,x+.22,0 if not i else y-3.3,y-1,z-.22,z+.22)
                yield from tokyo(x,y-1,z,np.sign(z))
            yield 'lintel',block(-r-.7,r+.7,y-.36,y,z-.18,z+.18)
        for x in (-r,0,r):
            yield 'beam',block(x-.16,x+.16,y,y+.32,-a*.5-2,a*.5+2)
        if i<2:
            for z in (-2.5,2.5) if not i else (-1.5,1.5):
                yield 'transfer',block(-r,r,y+.32,y+.7,z-.22,z+.22)
            # Screen the rectangular throat up to the next lintel.
            w,d = a-run,a*.5+3-run
            for sign in (-1,1):
                z = sign*(d-.08)
                yield 'screen',block(-w,w,y+rise,y+4,z-.08,z+.08)
                for u in np.arange(-w,w,.25):
                    yield 'renji',block(u,u+.045,y+rise,y+4,*sorted((sign*d,sign*(d+.08))))
                x = sign*(w-.08)
                yield 'screen',block(x-.08,x+.08,y+rise,y+4,-d+.16,d-.16)
        for sign in (-1,1):
            z = sign*(a*.5+1.25)
            t = 1.75/run
            yield 'purlin',block(-r,r,y+.32,y+rise*(.48*t+.52*t*t)-.15,z-.1,z+.1)
        yield from sori(a,a*.5+3,run,rise,y,18)
    yield 'ridge',block(-.18,.18,19,19.42,-.72,.72)
    for z in (-3,3):
        yield 'altar',block(-2,2,0,1,z-.63,z+.63)
        for x in (-1,0,1):
            yield 'gold',block(x-.25,x+.25,1,2.35,z-.25,z+.25)


def members():
    yield 'water',block(-50,50,-6,-5,-42,42)
    for x in range(-50,51,20):
        for z in (-5,0,5):
            yield 'ishi',block(x-.9,x+.9,-8,-3,z-.9,z+.9)
            yield 'pile',block(x-.54,x+.54,-3,-1.42,z-.54,z+.54)
        yield 'bolster',block(x-.72,x+.72,-1.42,-.8,-6,6)
    for x in range(-40,41,20):
        for z in (-5,5):
            yield from place(truss(),x,z,2 if x>0 else 0)
        for j in range(20):
            u = x+j-10
            yield 'sleeper',block(u+.3,u+.7,-.8,-.16,-4.52,4.52)
            for k in range(4):
                v = u+k*.25
                yield 'board',block(v,v+.25,-.16,0,-4.52,4.52)
        if x:
            for dx in range(-8,9,4):
                yield from market(x+dx)
    yield from shrine()
