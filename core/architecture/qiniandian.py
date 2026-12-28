"""Beijing Hall of Prayer study. Four seasons, twelve months, twelve watches."""
from math import pi, sin, cos, tau
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, solid, _U, _V, _W
from .huanghe import turn

RINGS = ((15, 8, 12), (10, 14, 12), (5, 20, 4))


def capital(r, h):
    """Outrigger slides radially into the open ends of a dovetailed head."""
    head = [(-1.45,0),(1.45,0),(1.45,.72),(.2,.72),(.32,.32),
            (-.32,.32),(-.2,.72),(-1.45,.72)]
    tail = [(-.32,.32),(.32,.32),(.2,.72),(.28,.72),(.28,1.2),
            (-.28,1.2),(-.28,.72),(-.2,.72)]
    for role,profile,length,offset in [('head',head,1,0),('tail',tail,5,.25)]:
        m = extrude_profile(profile,length)
        x,y,z = m.vertices.T
        m.vertices = np.column_stack((r+offset-z,h+y,x))
        yield role,m
    for j in range(3):
        y = h-.9+j*.3
        w = .54+.39*j
        yield 'dou',block(r-.5,r+.5,y,y+.3,-w,w)


def wedge(a,b,y,d,i,n,drop=0,width=1):
    radius = a+(b-a)*_U
    t = tau*(i+(.5+(_W-.5)*width))/n
    return solid(np.column_stack((radius*np.cos(t),y+d*_V+drop*_U,radius*np.sin(t))))


def roof(r,h):
    inner = r-4.5
    for j in range(16):
        a = inner+j*.5
        def level(x):
            return h+1.68+(.065 if r>5 else .11)*((r+3.5-x)**2-2.25)
        y = level(a)
        slope = level(a+.5)-y
        for i in range(192):
            yield 'blue',wedge(a,a+.5,y,.14,i,192,slope)
            yield 'roll',wedge(a,a+.5,y+.14,.085,i,192,slope,.24)
            if i%4==0:
                yield 'rafter',wedge(a,a+.5,y-.2,.2,i,192,slope,.65)
    for i in range(96):
        yield 'purlin',wedge(r+2,r+2.38,h+1.2,.28,i,96)
        yield 'gold',wedge(r+3.42,r+3.5,level(r+3.5)-.22,.22,i,96)
        if r>5:
            yield 'drum',wedge(inner-.2,inner,level(inner),h+7.2-level(inner),i,96)
            yield 'gold',wedge(inner,inner+.06,h+6.7,.12,i,96)


def cylinder(radius,low,high,x=0):
    return trimesh.creation.cylinder(radius,high-low,sections=24).apply_transform(
        [[1,0,0,x],[0,0,1,(high+low)/2],[0,-1,0,0],[0,0,0,1]])


def members():
    for r,h,n in RINGS:
        for k in range(n):
            angle = k*tau/n
            yield from turn(capital(r,h),angle)
            yield from turn([('foot',cylinder(.81,0,.42,r)),
                             ('column',cylinder(.5,.42,h-.9,r)),
                             ('collar',cylinder(.54,h-1.34,h-1.1,r))],angle)
        for i in range(96):
            yield 'belt',wedge(r-.19,r+.19,h-1.8,.46,i,96)
        yield from roof(r,h)
    # Stepped central caisson and gilded apex.
    for j in range(9):
        for i in range(48):
            yield 'gold' if j%2 else 'dou',wedge(4.5-j*.5-.46,4.6-j*.5,21.2+j*.81,.81,i,48)
    for j,radius in enumerate((.5,1,.67,.91,.99,.91,.65,.3,.14)):
        yield 'gold',cylinder(radius,28.47+j*.52,28.99+j*.52)
    for i in range(192):
        for j in range(3):
            r = 28-3*j
            y = -4.5+1.5*j
            yield 'marble',wedge(.01,r,y,1.5,i,192)
            if 3<=i%48<45:
                yield 'marble',wedge(r-.4,r-.18,y+1.5,1.14,i,192,width=.29)
                yield 'marble',wedge(r-.4,r-.18,y+2.5,.14,i,192)
        if 4<=i%48<44:
            yield 'screen',wedge(14.9,15.1,0,6.2,i,192,width=.32)
            for j in range(10):
                yield 'screen',wedge(14.89,15.11,.35+j*.56,.09,i,192)
        yield 'frieze',wedge(14.82,15.18,6.2,.9,i,192)
    for side in range(4):
        for j in range(24):
            x = 31-j*.375
            yield from turn([('marble',block(x-.375,x,-4.5,-4.5+(j+1)*.1875,-2,2))],side*pi/2)
    for j in range(4):
        yield 'altar',block(-3+j*.4,3-j*.4,j*.33,(j+1)*.33,-1.4,1.4)
