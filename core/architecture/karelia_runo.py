"""Runo — imagined Finnish Karelian cross church in five spruce cribs, Y up."""
from math import pi
import numpy as np
import trimesh
from .woolhall import block, cut_stock, brace
from .garan import place


def ring(r, pin=0, doors=()):
    """Complementary lap beds pitched eastward for drainage. Bore only bell frames."""
    if pin and not .05 <= pin <= .15:
        raise ValueError('drift half width')
    def strip(a):
        return [a-.3,a-pin,a+pin,a+.3] if pin else [a-.3,a+.3]
    edges = [-r-.8,*strip(-r),-2,2,*strip(r),r+.8]
    for side in range(4):
        upper = side%2
        a = r if side<2 else -r
        for half in ((-1,1) if side in doors else (0,)):
            def keep(i,j,k):
                u = (edges[i]+edges[i+1])/2
                if half and half*u<2:
                    return False
                d = abs(abs(u)-r)
                return d>.3 or (j==upper and not (pin and d<pin and k==1))
            m = cut_stock(edges,[0,.25,.5],strip(a),keep)
            if upper:
                m.vertices = m.vertices[:,[2,1,0]]
                m.invert()
            x,y,z = m.vertices.T
            bed = y==.25
            y[bed] += .25*(x[bed]-np.sign(x[bed])*r)
            yield ('transom' if upper else 'rail'),m
    if pin:
        for x in (-r,r):
            for z in (-r,r):
                yield 'drift',block(x-pin,x+pin,-.22,.79,z-pin,z+pin)


def lathe(role, profile, y):
    m = trimesh.creation.revolve(profile,sections=36)
    m.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    yield role,m.apply_translation([0,y,0])


def roof(r,h):
    # Shingle courses laid on a flared skirt, then on a steep tent.
    n = 4*r
    def node(i):
        t = i/n
        return r+1.4-(r+.5)*t,h+r*(.47*t+1.02*t*t)
    # Square eave plate carried across the ends of the two high ties.
    for role,m in ring(r-.5):
        yield 'plate',m.apply_translation([0,h-.5,0])
    for i in range(n):
        w,y = node(i)
        v,b = node(i+1)
        for k in range(-4,5):
            rib = block(-.08,.08,-.32,0,v,w)
            x,u,z = rib.vertices.T
            x += k*z/5
            u += np.where(z==w,y,b)
            for turn in range(4):
                yield from place([('rafter',rib.copy())],0,0,turn)
        count = int(5*w)
        for j in range(count):
            m = block(-1+2*j/count,-1+2*(j+.99)/count,0,.14,v,w)
            x,u,z = m.vertices.T
            x *= z
            u += np.where(z==w,y,b)
            role = ('silver','ash','smoke')[(i*7+j*13+j//4)%3] if i%9 else 'copper'
            for turn in range(4):
                yield from place([(role,m.copy())],0,0,turn)
    _,top = node(n)
    yield from lathe('copper',[(0,0),(1.4,0),(1.3,.4),(1.3,1.5),(2,2),(2.3,3),
                               (2.1,3.8),(1,5),(.22,6.6),(0,6.6)],top)
    yield 'gold',block(-.1,.1,top+6.6,top+9,-.1,.1)
    yield 'gold',block(-.86,.86,top+8,top+8.17,-.1,.1)


def tower(r,h):
    main = r==10
    for j in range(4*r):
        x = j*.5-r
        yield 'floor',block(x,x+.495,0,.5,-r,r)
    for j in range(4*r):
        z = .5*j-r
        for k in range(-5,6):
            x = .28*k
            yield ('linen' if (j+abs(k))%6 in (0,1) else 'madder'),block(x-.14,x+.14,.5,.53,z,z+.5)
    for j in range(2*h-1):
        doors = (() if j>=12 else range(4) if main else (0,2))
        for role,m in ring(r,doors=doors):
            yield ('spruce' if j%3 else 'honey'),m.apply_translation([0,.5+.5*j,0])
    for s in (-1,1):
        for j in range(2*r-2):
            z = j-r+1.5
            for x in (3*s,(r-2)*s):
                yield 'foot',block(x-.12,x+.12,.5,1,z-.2,z+.2)
            yield 'seat',block(min(2.4*s,(r-1)*s),max(2.4*s,(r-1)*s),1,1.16,z-.26,z+.26)
        for t in (-1,1):
            x,z = s*(r-1),t*(r-1)
            yield 'mast',block(x-.4,x+.4,.5,h,z-.4,z+.4)
            yield 'knee',brace(x-.51*s,h-4,z,-s*3,4)
            yield "post",cut_stock([-.32,-.1,.1,.32],[h+.69,h+5.78,h+6],[-.32,-.1,.1,.32],
                                   lambda i,j,k:not(i==j==k==1)).apply_translation([4*s,0,4*t])
            yield 'strut',brace(4*s-.43*s,h+2,4*t,-s*2.6,4)
        for y in (h,h+7.3):
            yield 'tie',block(-r,r,y,y+.5,4*s-.42,4*s+.42)
        yield 'carrier',block(-3.8,3.8,h+6.5,h+7.3,4*s-.3,4*s+.3)
    for s in (-1,1):
        yield 'purlin',block(3*s-.25,3*s+.25,h+7.8,h+8.3,-r+.2,r-.2)
    for j in range(4*r):
        z = -r+.5*j
        yield 'deck',block(-r,r,h+.5,h+.69,z,z+.49)
    for role,m in ring(4,.1):
        yield role,m.apply_translation([0,h+6,0])
    for turn in range(4):
        def bells():
            yield 'loop',block(-.18,.18,h+5.3,h+6,3.82,4.18)
            for role,m in lathe('bronze',[(1.6,0),(1.2,.5),(.9,2.4),(.6,2.7),(0,2.7),
                                         (0,2.5),(.7,2.3),(1,.45),(1.38,0),(1.6,0)],h+2.6):
                yield role,m.apply_translation([0,0,4])
            yield 'gold',block(-.1,.1,h+2.2,h+5.1,3.9,4.1)
            for j in range(-18,19):
                yield 'baluster',block(.3*j-.05,.3*j+.05,h+.69,h+2,5.3,5.4)
            yield 'trim',block(-5.5,5.5,h+2,h+2.2,5.25,5.45)
        yield from place(bells(),0,0,turn)
    yield from roof(r,h+8.8)


def members():
    yield 'snow',block(-32,32,-.5,0,-32,32)
    yield from tower(10,23)
    for i in range(4):
        def arm():
            yield 'bridge',block(-2,2,0,.5,10,18)
            yield from place(tower(6,12+3*(i%2)),0,18)
        yield from place(arm(),0,0,i)
