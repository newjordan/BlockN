"""Matsue Funa: imagined lakeward approach below the black keep. Y up, metres.
External hauling tackle omitted; aprons rotate about X into the upright berth.
"""
import numpy as np
from . import matsue
from .garan import place
from .kigumi import block, sori
from .woolhall import cut_stock
from .dalarna_resning import spindle


def saddle():
    """Slide butterfly splines along X to bind the cap across the split."""
    y = [-.54,-.32,-.18,0,.18,.32,.44]
    z = [-.86,-.69,-.49,-.32,.32,.49,.69,.86]
    def waist(m):
        _,v,w = m.vertices.T
        neck = np.isclose(v,0)&np.isclose(abs(abs(w)-.59),.10)
        w[neck] = w[neck]*.5+np.sign(w[neck])*.295
        return m
    for half,role in enumerate(('bed','cap')):
        m = cut_stock([-.26,.26],y,z,lambda i,j,k:j//3==half and not (
            (k==3 and 1<=j<=4) or (k in (1,5) and j in (2,3))))
        yield role,waist(m)
    for k in (1,5):
        yield 'bowkey',waist(cut_stock([-.32,.32],y[2:5],z[k:k+2],lambda *_:True))
    # Square the outside of the replaceable bushing, retaining a round bore.
    m = spindle(.32,-.26,.26,.206)
    v = m.vertices[:,1:]
    outer = np.linalg.norm(v,axis=1)>.3
    v[outer] *= .32/abs(v[outer]).max(1)[:,None]
    yield 'bush',m


def apron():
    for x in (-2.1,2.1):
        yield 'bollard',block(x-.31,x+.31,-3,-.54,-.92,.92)
        yield from place(saddle(),x,0)
    yield 'trunnion',spindle(.2,-2.52,2.52)
    hub = spindle(.32,-1.74,1.74,.2)
    hub.vertices[:,2] = np.maximum(hub.vertices[:,2],-.28)
    yield 'hub',hub
    for x in (-1.47,0,1.47):
        yield 'rib',block(x-.12,x+.12,-.19,.02,-5.28,-.28)
    for j in range(20):
        yield 'leaf',block(-1.72,1.72,.02,.16,-5.28+j/4,-5.03+j/4)
    yield 'nose',block(-1.72,1.72,-.19,.16,-5.46,-5.28)


def stair():
    # Four flights of ten risers and four intermediate platforms.
    for bay in range(4):
        z,y = -6*bay,-2*bay
        for j in range(10):
            h = y-.2*(j+1)
            yield 'tread',block(-2,2,h-.2,h,z-.4*(j+1),z-.4*j)
        yield 'rest',block(-2,2,y-2.2,y-2,z-6,z-4)
        for s in (-1,1):
            x = 1.72*s
            for role,h,d in [('stringer',-.45,.30),('rail',1.1,.14)]:
                m = block(x-.11,x+.11,y+h-d,y+h,z-4,z)
                m.vertices[:,1] += .5*(m.vertices[:,2]-z)
                yield role,m
                yield role,block(x-.11,x+.11,y+h-d-2,y+h-2,z-6,z-4)
            for j in range(10):
                h = y-.2*j
                shoe = block(x-.11,x+.11,h-.45,h-.4,z-.4*(j+1),z-.4*j)
                v = shoe.vertices
                low = v[:,1]<h-.42
                v[low,1] += .5*(v[low,2]-z+.4*j)
                yield 'shoe',shoe
            yield 'packing',block(x-.11,x+.11,y-2.45,y-2.2,z-6,z-4)
            for j in range(1,10):
                u = z-.4*j+.2
                yield 'picket',block(x-.06,x+.06,y-.2*(j+1),y+.94-.2*j,u-.06,u+.06)
        for u,h in [(z,y),(z-4,y-2)]:
            yield 'transom',block(-2.8,2.8,h-1.11,h-.75,u-.14,u+.14)
            for x in (-2.6,2.6):
                yield 'pile',block(x-.18,x+.18,-11.1,h-1.11,u-.18,u+.18)
                yield 'mast',block(x-.18,x+.18,h-.75,4+u/3,u-.18,u+.18)
            yield 'tie',block(-2.82,2.82,4+u/3,4.3+u/3,u-.16,u+.16)
            yield 'king',block(-.14,.14,4.3+u/3,6.4+u/3,u-.14,u+.14)
    for x in (-2.6,0,2.6):
        h = 6.4 if not x else 4.3
        m = block(x-.14,x+.14,h,h+.25,-24,0)
        m.vertices[:,1] += m.vertices[:,2]/3
        yield 'purlin',m
    for s in (-1,1):
        for j in range(80):
            for i in range(10):
                m = block(*sorted([.36*i*s,.36*(i+1)*s]),6.65,6.78,-.3*(j+1),-.3*j)
                x,y,z = m.vertices.T
                y += z/3-.81*abs(x)+.42*(x/3.6)**6
                yield 'kawara',m
    for j in range(30):
        yield 'quay',block(-2.8,2.8,-8.23,-8,-24.25-j/4,-24-j/4)
    for x in (-2.1,2.1):
        yield 'beam',block(x-.2,x+.2,-8.62,-8.23,-31.08,-24)
        for u in (-24.3,-28,-30.8):
            yield 'pile',block(x-.2,x+.2,-11.1,-8.62,u-.2,u+.2)
    for r,m in apron():
        yield r,m.apply_translation([0,-8.16,-32])


def members():
    yield 'lake',block(-64,64,-12,-9,-76,22)
    yield 'bank',block(-18,18,-11,0,-28,16)
    yield from matsue.members()
    yield 'promenade',block(-54,54,-.46,0,-32,-28)
    for x in range(-48,49,12):
        for u in (-5,5):
            yield 'pier',block(x+u-.36,x+u+.36,-11,-.46,-31,-29)
        yield from place(stair(),x,-32)
        yield from place(sori(6,3.5,3.42,2,4.85,6),x,-30)
        for a in (-5,5):
            for z in (-31.6,-28.4):
                yield 'pillar',block(x+a-.21,x+a+.21,0,4.42,z-.21,z+.21)
            yield 'cross',block(x+a-.21,x+a+.21,4.42,5.44,-32,-28)
        for z in (-31.6,-28.4):
            yield 'plate',block(x-4.79,x+4.79,5.1,5.44,z-.2,z+.2)
