"""Lake stair: five revolutions from the lower loggia to an arcaded lantern."""
from math import sin, cos, pi, tau
import numpy as np
from .historic import hull, sector_mesh


CX, CZ = -28.5, 16.6
PITCH = tau/32
START = -pi/2 + 2*PITCH
TOP = 22.05 + 5*4.7


def stair_tower(c, X, Y, Z):
    def stone(role, a, b, r, R, lo, hi, **tags):
        mesh = sector_mesh(0,0,r,R,a,b,lo,hi)
        mesh.apply_scale([X(1),Y(1)-Y(0),Z(1)])
        mesh.apply_translation([X(CX),Y(0),Z(CZ)])
        c.mesh(role,mesh,**tags)

    # Battered foot and shaft with two doorways and rising slit lights.
    c.ring('tower',X(CX),Z(CZ),.56*min(X(1),Z(1)),.46*min(X(1),Z(1)),Y(-6),Y(TOP+1))
    for row in range(48):
        y = -6.15+row*28.2/48
        for j in range(16):
            a = (2*j+row%2)*PITCH
            stone('tower',a,a+2*PITCH,2.2,3+max(0,12-row)*.065,y,y+28.2/48)
    for turn in range(5):
        base = 22.05+turn*4.7
        for row in range(8):
            y = base+row*4.7/8
            for j in range(32):
                if turn<2 and j>=28 and row<5:
                    continue
                if j in (5,13,18) and 2+j//4 <= row < min(7,5+j//4):
                    continue
                a = START+j*PITCH
                stone('tower',a,a+PITCH,2.2,3,y,y+4.7/8)
        for j in range(28):
            a = START+j*PITCH
            y = base+(j+1)*4.7/28
            stone('stair',a,a+PITCH,.42,2.42,y-.26,y,vice=28*turn+j)
    for i in range(6):
        y = 22.05+i*4.7
        for j in range(4):
            a = START-(j+1)*PITCH
            stone('web',a,a+PITCH,.42,3 if i<2 else 2.42,y-.32,y,landing=i*4+j)
        if i<2:
            c.slab('pavement',X(CX-1.1),X(CX+1.1),Z(11.6),Z(13.9),Y(y-.35),Y(y))
            for s in (-1,1):
                c.ashlar("cornice",(X(CX+s*.88),Y(y-.6),Z(12.7)),(X(.36),Y(.5)-Y(0),Z(2.65)))
                c.ashlar('dress',(X(CX+s),Y(y+.49),Z(12.7)),(X(.2),Y(.98)-Y(0),Z(2.2)))
    # Corbelled promenade around the open well.
    for j in range(32):
        a = j*PITCH
        for k in range(4):
            y = TOP-1.6+.4*k
            stone('cornice',a,a+PITCH,2.9,3.35+.34*k,y,y+.4)
        stone('dress',a,a+PITCH,4.05,4.37,TOP,TOP+.95)
        if j not in range(22,26):
            stone('rib',a,a+PITCH,2.2,2.39,TOP,TOP+.95)
        stone('cornice',a,a+PITCH,3.45,4.4,TOP+4.55,TOP+5)
        for k in range(9):
            def point(t,n):
                r = (.18+3.38*cos(t)) if not n else (.18+3.85*cos(t))
                return r,TOP+5+(2.55+.43*n)*sin(t)
            pts = []
            for l in (k,k+1):
                for n in (0,1):
                    r,y = point(l*pi/18,n)
                    for t in (a,a+PITCH):
                        pts.append((X(CX+r*cos(t)),Y(y),Z(CZ+r*sin(t))))
            c.mesh('rib' if j%4==0 else 'web',hull(pts),cupola=9*j+k)
        plane = [(X(CX+r*cos(t)),Y(y),Z(CZ+r*sin(t))) for r,y,t in
                 ((4.6,5+TOP,a),(4.6,5+TOP,a+PITCH),(.09,16+TOP,a+PITCH),(.09,16+TOP,a))]
        c.roof_plane('spire',plane,piece=1.3,course=.8)
    c.add('pinnacle',(X(CX),Y(TOP+12),Z(CZ)),(X(.36),Y(9)-Y(0),Z(.36)))
    for i in range(8):
        a = i*pi/4
        def local(u,y,v):
            return X(CX+v*cos(a)-u*sin(a)),Y(TOP+y),Z(CZ+v*sin(a)+u*cos(a))
        for k in range(5):
            pts = [local(u,y,v) for u in (-2.16,-1.06) for y in (.65*k,.65*(k+1)) for v in (3.39,3.98)]
            c.mesh('dress',hull(pts))
        c.mesh("cornice", hull([local(u,y,v) for u in (-2.22,-.98)
                                for y in (3.05,3.25) for v in (3.28,4.07)]))
        for k in range(13):
            pts = [local(r*cos(t),3.25+r*sin(t),v) for r in (1.1,1.43)
                   for t in (k*pi/13,(k+1)*pi/13) for v in (3.39,3.98)]
            c.mesh('rib',hull(pts),lantern_arch=13*i+k)


def intact(parts):
    return all({p.parameters[tag] for p in parts if tag in p.parameters} == set(range(n))
               for tag,n in [('vice',140),('landing',24),('cupola',288),('lantern_arch',104)])


def walk():
    """Canonical walking lines in reflected export coordinates."""
    for i in range(6):
        y = 34.05+i*4.7
        if i<2:
            for z in np.arange(9,15,.14):
                for dx in (-.33,0,.33):
                    yield CX+dx,y,-z
        for j in range(-4,28 if i<5 else 0):
            a = START+(j+.5)*PITCH
            h = y+max(0,j+1)*4.7/28
            for r in (1.15,1.5,1.85):
                yield CX+r*cos(a),h,-CZ-r*sin(a)
    for r in np.arange(1.6,3.2,.1):
        yield CX,y,-CZ+r
    for j in range(128):
        a = tau*j/128
        for r in (2.74,3,3.25):
            yield CX+r*cos(a),y,-CZ-r*sin(a)


def clear(triangles):
    """Vertical triangle intersections, not overlapping AABBs of wedge treads."""
    low,high = triangles.min(1),triangles.max(1)
    near = ((low<[CX+4,61,-8]) & (high>[CX-4,34,-21])).all(1)
    tri = triangles[near]
    low,high = low[near],high[near]
    for x,y,z in walk():
        hits = tri[((low< [x+.001,y+2.05,z+.001]) & (high>[x-.001,y-.001,z-.001])).all(1)]
        a,b,c = hits.transpose(1,0,2)
        u,v = (b-a).T,(c-a).T
        det = u[0]*v[2]-v[0]*u[2]
        dx,dz = x-a[:,0],z-a[:,2]
        with np.errstate(invalid='ignore',divide='ignore'):
            s,t = (dx*v[2]-dz*v[0])/det,(dz*u[0]-dx*u[2])/det
            h = (a[:,1]+s*u[1]+t*v[1]-y)[(s>=-1e-5)&(t>=-1e-5)&(s+t<=1.00001)]
        if not (abs(h)<.001).any() or ((h>.001)&(h<2.05)).any():
            return False
    return True
