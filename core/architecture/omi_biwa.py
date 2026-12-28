"""Ōmi lake procession, a conjectural three-raft sanctuary. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent


SPAN = np.hypot(12.4,1.6)


def knuckle(angle):
    """Offset oak eyes with flat tails, running on a collar-retained hardwood pin."""
    if abs(angle)>.25:
        raise ValueError('gangway pitch')
    yield 'pin',trimesh.creation.cylinder(.118,1.04,sections=32)
    for s in (-1,1):
        m = trimesh.creation.annulus(.12,.26,height=.4,sections=32)
        x,y,z = m.vertices.T
        # Extend the outer quadrant into a rectangular tenon shoulder.
        outer = np.hypot(x,y)>.2
        tail = outer & (x*s>.18)
        x[tail] = s*.8
        y[tail] *= .22/(.26*np.sin(np.pi/4))
        z += s*.21
        if s>0:
            m.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
        yield 'shore' if s<0 else 'leaf',m
        ring = trimesh.creation.annulus(.118,.185,height=.1,sections=32)
        yield 'collar',ring.apply_translation([0,0,s*.47])


def walkway():
    for z in (-1.5,1.5):
        yield 'stringer',block(.8,SPAN-.8,-.22,.22,z+.01,z+.41)
        for x in np.linspace(1,SPAN-1,9):
            yield 'red',block(x-.08,x+.08,.36,1.45,z-.08,z+.08)
            yield 'gold',block(x-.1,x+.1,1.45,1.55,z-.1,z+.1)
        for y in (.78,1.24):
            yield 'red',block(.82,SPAN-.82,y,y+.1,z-.08,z+.08)
    for a,b in zip(np.linspace(.8,SPAN-.8,41),np.linspace(.8,SPAN-.8,41)[1:]):
        yield 'tread',block(a,b,.22,.36,-2,2)


def crossing(angle):
    dx,dy = SPAN*np.cos(angle),SPAN*np.sin(angle)
    for z in (-1.5,1.5):
        yield from place(knuckle(angle),0,z)
        for role,m in knuckle(-angle):
            yield role,m.apply_scale([-1,1,1]).apply_translation([dx,dy,z])
    turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for x,h in ((-.8,0),(dx,dy)):
        yield "landing",block(x,x+.8,h+.28,h+.36,-2,2)
    # Toe bridges ride above the barrels, supported by the end treads.
    for x in (0,SPAN-1.1):
        yield 'toe',block(x,x+1.1,.36,.42,-2,2).apply_transform(turn)
    for role,m in walkway():
        yield role,m.apply_transform(turn)


def pavilion(levels):
    for n in range(levels):
        a,b = 10-n,6-.5*n
        foot = 9*n
        h = foot+5.4
        for x in range(-a,a+1,2):
            yield from place(wedged_bent(b,0,foot,h),x,0,1)
            for s in (-1,1):
                yield from tokyo(x,h,s*b,s)
                if x==a or (not n and abs(x+1)<4):
                    continue
                yield 'paper',block(x+.2,x+1.8,foot,h-.83,s*b-.05,s*b+.05)
                for j in range(7):
                    u = x+.35+.2*j
                    yield 'renji',block(u,u+.07,foot,h-.83,s*(b+.09)-.04,s*(b+.09)+.04)
        for s in (-1,1):
            z = s*(b+.32)
            yield 'red',block(-a-.5,a+.5,h+.64,h+.96,z-.22,z+.22)
        for x in range(-a,a+1,2):
            yield 'fly',block(x-.14,x+.14,h+.96,h+1.2,-b-2,b+2)
        top = n==levels-1
        yield from sori(a+2,b+2,b+1.6 if top else 2.1,3.8 if top else 2,h+1.38,12 if top else 7)
        if top:
            yield 'ridge',block(b-a-.4,a-b+.4,h+5.18,h+5.7,-.4,.4)
            for s in (-1,1):
                x = s*(a-b)
                for j in range(6):
                    yield 'gold',block(x-.24,x+.24,h+5.7+j*.23,h+5.93+j*.23,-.25,.25)
                    x += s*.06*j
        else:
            for x in range(-a+1,a,2):
                for s in (-1,1):
                    z = s*(b-.5)
                    yield 'red',block(x-.17,x+.17,h+1.46,h+3.38,z-.17,z+.17)
            for s in (-1,1):
                z = s*(b-.5)
                yield 'transfer',block(-a-.14,a+.14,h+1.2,h+1.46,z-.17,z+.17)
            yield 'deck',block(-a+.12,a-.12,h+3.38,h+3.6,-b+.12,b-.12)


def court(levels):
    # Four independent pontoon banks around a moon pool.
    for s in (-1,1):
        for x0,x1,z0,z1 in [(-17,17,9,27),(7,17,-9,9)]:
            l,r = sorted((s*x0,s*x1))
            f,b = sorted((s*z0,s*z1))
            for i in range(l,r,2):
                yield 'hull',block(i+.06,i+1.94,-2.8,-.5,f,b)
            for x in (l,r-.25):
                yield 'rim',block(x,x+.25,-.5,-.2,f,b)
            for j in range(9):
                yield 'sill',block(l+.25,r-.25,-.5,-.2,f+2*j+.75,f+2*j+1.25)
            for j in range(4*(r-l)):
                yield 'board',block(l+j*.25,l+(j+1)*.25,-.2,0,f,b)
        for x in (s*7.3,s*16.7):
            for z in range(-9,10,2):
                if abs(x)>10 and 3<abs(z)<9:
                    continue
                yield 'red',block(x-.1,x+.1,0,3,z-.1,z+.1)
                yield 'paper',block(x-.32,x+.32,3,3.9,z-.32,z+.32)
                yield 'gold',block(x-.4,x+.4,3.9,4,z-.4,z+.4)
    yield from place(pavilion(levels),0,18)
    yield from place(pavilion(1),0,-18)


def members():
    for i in (-1,0,1):
        for role,m in court(3 if i else 5):
            yield role,m.apply_translation([48*i,0 if i else 1.6,0])
    for s in (-1,1):
        for z in (-6,6):
            for role,m in crossing(-s*np.arctan2(1.6,12.4)):
                yield role,m.apply_translation([24*s-6.2,.8+.8*s-.28,z])
