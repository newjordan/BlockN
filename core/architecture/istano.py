"""Istano Basa study. Three linked saddle roofs and two detached rangkiang."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, _U, _V, _W


def fork(x, z, seat):
    """Flared post head with a vertical drive key against the east cheek."""
    outline = [(-.24,.3-seat),(.24,.3-seat),(.24,-.55),(.4,-.22),
               (.4,.52),(.29,.52),(.19,0),(-.15,0),(-.15,.52),
               (-.4,.52),(-.4,-.22),(-.24,-.55)]
    yield 'fork', extrude_profile(outline,.48).apply_translation((x,seat,z))
    key = [(.15,0),(.19,0),(.315,.65),(.15,.65)]
    yield 'drive', extrude_profile(key,.6).apply_translation((x,seat,z))


def roof(a, b, eave, rise, n, *, overhang=1.5):
    """Common station grid for ijuk courses, exposed rib soffits and gable screens."""
    width = a+overhang
    depth = b+2
    nx = int(4*width)

    def height(x, v):
        t = (x/width+1)*n/2
        u = abs(2*(t-np.minimum(n-1,np.floor(t)))-1)
        return eave+rise*((1+1.25*u**4)*(1-v)**1.8+.18*u**4*v)

    # Close the changing gap above the longitudinal walls, under the rafters.
    for i in range(4*a):
        x = -a+.5*(i+_U)
        for sign in (-1,1):
            bottom = eave-.4
            top = height(x,b/depth)-.2
            yield 'fan', solid(np.column_stack((x,bottom+(top-bottom)*_V,
                                                sign*b+.16*(_W-.5))))
    for i in range(nx):
        x = width*(2*(i+_U)/nx-1)
        h = height(x,0)
        yield 'crest', solid(np.column_stack((x,h+.16+.32*_V,.36*_W-.18)))
        yield "spine", solid(np.column_stack((x,h-.32+.32*_V,.32*_W-.16)))
        for j in range(-18,18):
            v = abs(j+_W)/18
            z = depth*(j+_W)/18
            y = height(x,v)
            yield ('ijuk','fibre','ijuk','charcoal')[i%4], solid(np.column_stack((x,y+.16*_V,z)))
            if i%2==0:
                # Interpolate the rib along the chord, not the analytic curve.
                f = .34+.32*_U
                xx = x.min()+np.ptp(x)*f
                yy = height(x.min(),v)*(1-f)+height(x.max(),v)*f
                yield 'rib', solid(np.column_stack((xx,yy-.2+.2*_V,z)))
            if i in (0,nx-1):
                xx = x-width*np.sign(x)+a*np.sign(x)
                top = height(xx,v)
                yield 'fan', solid(np.column_stack((xx,eave-.4+(top-eave+.4)*_V,z)))
    for i in range(n+1):
        x = width*(2*i/n-1)
        h = height(x,0)+.48
        r = .18-.16*_V
        yield 'tip', solid(np.column_stack((x+r*(2*_U-1),h+1.65*_V,r*(2*_W-1))))


def panel(x,z,base,top,side):
    """Four metre bay: paired shutters over a carved diamond apron."""
    for k in range(16):
        p = x-2+k*.25
        yield 'lacquer', block(p,p+.25,base,base+1.5,z-.09,z+.09)
        yield 'screen', block(p+.06,p+.19,base+1.5,top-1,z-.08,z+.08)
        yield 'lacquer', block(p,p+.25,top-1,top,z-.09,z+.09)
    for k in range(4):
        p = x-1.5+k
        for h,r in ((base+.75,.47),(top-.5,.34)):
            for t in (1,-1):
                for s in (1,-1):
                    u = (_U if t==1 else 1-_U)
                    xx = p+t*r*u
                    y = h+s*r*(1-u)+.12*(_V-.5)
                    yield 'gilt' if s==1 else 'leaf', solid(np.column_stack((xx,y,z+side*.15+.12*(_W-.5))))
    for h in (base+1.5,top-1):
        yield 'gilt', block(x-2,x+2,h-.08,h+.08,z-.17,z+.17)


def house(grain=False):
    a,b,seat,eave,rise = (4,4,4,10,5) if grain else (30,8,5,15,9)
    floor = seat+1
    for x in range(-a,a+1,4):
        yield 'bearer', block(x-.15,x+.15,seat,seat+.52,-b-.7,b+.7)
        for z in range(-b,b+1,4):
            yield 'ishi', block(x-.57,x+.57,0,.3,z-.57,z+.57)
            yield from fork(x,z,seat)
            for j in range(5):
                h = seat-1.1-j*.54
                yield 'collar' if j%2 else 'gilt', block(x-.29,x+.29,h,h+.1,z-.29,z+.29)
            yield 'pillar', block(x-.19,x+.19,floor,eave-.4,z-.19,z+.19)
        yield 'tie', block(x-.2,x+.2,eave-.4,eave,-b-2,b+2)
        t = (x/(a+1.5)+1)*(1 if grain else 3)/2
        u = abs(2*(t-int(t))-1)
        yield 'king', block(x-.15,x+.15,eave,eave+rise*(1+1.25*u**4)-.32,-.15,.15)
    for z in np.arange(-b-.5,b+1,1.):
        yield 'joist', block(-a-.6,a+.6,seat+.52,floor-.14,z-.14,z+.14)
    for j in range(-4*a-2,4*a+2):
        yield 'board', block(j*.25,j*.25+.25,floor-.14,floor,-b-.5,b+.5)
    for s in (-1,1):
        for x in range(-a+2,a,4):
            if not grain and x==0 and s==-1:
                continue
            for side in (-1,1):
                u = _U if side==1 else 1-_U
                xx = x+side*(.22+1.54*u)
                yy = seat-.24-1.6*u+.24*_V
                yield 'brace', solid(np.column_stack((xx,yy,s*b+.22*(_W-.5))))
            yield from panel(x,s*b,floor,eave-.4,s)
        for z in range(-b+2,b,4):
            for role,m in panel(z,-s*a,floor,eave-.4,-s):
                m.vertices = m.vertices @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
                yield role,m
    if not grain:
        for j in range(30):
            z = -17.5+j*.3
            yield 'tread', block(-2,2,j*.2,j*.2+.2,z,z+.3)
        for x in (-1.8,1.8):
            for role,h in (('string',-.3),('rail',1.1)):
                yield role, solid(np.column_stack((x+.16*_U,6*_W+h+.2*_V,9*_W-17.5)))
            for j in range(0,30,2):
                z = -17.5+j*.3
                yield 'baluster', block(x,x+.16,j*.2,j*.2+1.3,z,z+.14)
    yield from roof(a,b,eave,rise,1 if grain else 3)


def members():
    yield from house()
    for s in (-1,1):
        for role,m in house(True):
            yield role,m.apply_translation((s*23,0,-20))
