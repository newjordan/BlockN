"""Kumasi-inspired procession court. Invented folding timber suns, metres Y up.
Cloth is re-cut per pose; only the frame is a rigid linkage.
"""
from math import cos, sin, pi, tan, sqrt
import numpy as np
import trimesh
from .kigumi import block, solid
from .garan import place
from .stave import _round_stock

STEP = pi/6


def eye(left,right,z,width):
    """Rectangular lug with a through bore, axis local Z."""
    # Four points per quadrant; corners coincide with octant bisectors.
    pts = []
    faces = []
    for i in range(16):
        x,y = cos(i*pi/8),sin(i*pi/8)
        a,b = x/max(abs(x),abs(y)),y/max(abs(x),abs(y))
        for r,s in ((a*(right if a>0 else left),b*.16),(.083*x,.083*y)):
            pts.extend([(r,s,z),(r,s,z+width)])
        u,v = 4*i,4*((i+1)%16)
        for p,q,r,s in ((u,v,v+1,u+1),(u+2,u+3,v+3,v+2),
                        (u,u+2,v+2,v),(u+1,v+1,v+3,u+3)):
            faces.extend([(p,q,r),(p,r,s)])
    return trimesh.Trimesh(pts,faces,process=False)


def pose(drop):
    # Equal four metre lever and strut give an isosceles triangle.
    if not 2 <= drop <= 6:
        raise ValueError('outside runner travel')
    return sqrt(1-(drop/8)**2),drop/8


def sector(h,drop):
    c,s = pose(drop)
    def joint(m,x,y,t=0):
        if t:
            m.vertices[:] = m.vertices @ [[c,t*s,0],[-t*s,c,0],[0,0,1]]
        return m.apply_translation([x,y,0])

    for y,name in ((h-drop,'runner'),(h,'crown')):
        r = .41 if name=='runner' else .4
        yield name,solid([(x,y+v,t*x*tan(STEP/2)) for x in (r,.78)
                          for v in (-.23,.23) for t in (-1,1)])
    for z in (-.19,.09):
        yield 'fork',joint(eye(.32,.16,z,.1),1.1,h-drop)
    yield 'tongue',joint(eye(.32,.16,-.08,.16),1.1,h)
    for x,y in ((1.1,h-drop),(1.1,h),(1.1+4*c,h-drop/2)):
        yield 'pin',_round_stock((x,y,-.19),(x,y,.19),.08)
        for t in (-1,1):
            yield 'head',_round_stock((x,y,t*.19),(x,y,t*.24),.12)
    for z,t,name in ((-.08,1,'strut'),(-.19,-1,'blade'),(.09,-1,'blade')):
        w = .16 if t==1 else .1
        y = h-drop if t==1 else h
        for u in (0,4):
            yield name+'Eye',joint(eye(.16,.16,z,w),1.1+u*c,y+t*u*s,t)
        yield name,joint(block(.16,3.84,-.16,.16,z,z+w),1.1,y,t)
        if t<0:
            yield 'tip',joint(block(4.16,8,-.16,.16,z,z+w),1.1,y,t)


def gore(i,h,drop,field):
    c,s = pose(drop)
    def panel(a,b,u,v,offset,depth):
        return solid([(r*(1+t*(cos(STEP)-1)),h-d*s+.16*c+offset+k,r*t*sin(STEP))
                      for d in (a,b) for r in [1.1+d*c+.16*s]
                      for k in (0,depth) for t in (u,v)])
    for j in range(20):
        for k in range(6):
            d = abs(k-2.5)+abs(j%10-4.5)*.7
            color = 'gold' if 2<d<3 else 'ink' if d<=2 else field
            yield color,panel(j*.4,(j+1)*.4,k/6,(k+1)/6,0,.055)
    for k in range(10):
        length = .94-.13*abs(k-4.5)
        yield field,panel(7.97,8,k/10,(k+1)/10,-length,length)
        yield 'gold',panel(7.97,8,k/10,(k+1)/10,-length-.11,.11)
        if k%2==i%2:
            yield 'fringe',panel(7.97,8,(k+.43)/10,(k+.57)/10,-length-.55,.44)


def sun(h,drop,field):
    yield 'base',block(-1,1,0,.7,-1,1)
    for i in range(12):
        a = i*STEP
        rot = np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])
        for parts in (sector(h,drop),gore(i,h,drop,field)):
            for role,m in parts:
                m.vertices[:] = m.vertices @ rot
                yield role,m
    yield 'shaft',trimesh.creation.cylinder(.4/cos(STEP/2),sections=12,
        segment=[(0,.7,0),(0,h+.23,0)]).apply_transform(
        trimesh.transformations.rotation_matrix(STEP/2,[0,1,0]))
    for j in range(12):
        y = .7+j*.5
        yield 'band',_round_stock((0,y,0),(0,y+.16,0),.47)
    for j in range(14):
        y = h+.23+j*.24
        radius = 1.35 if j==0 else .18+.57*sin(pi*j/14)**2
        yield 'gold' if j%3 else 'bronze',_round_stock((0,y,0),(0,y+.24,0),radius)
    for t in (-1,1):
        for j in range(4):
            x = t*(3+j*1.33)
            for z in (-3,-1,1,3):
                yield 'leg',block(x-.21,x+.21,0,.42,z-.12,z+.12)
            yield 'seat',block(x-.35,x+.35,.42,.56,-3.3,3.3)


def members():
    yield 'earth',block(-46,46,-1,-.22,-46,46)
    for j in range(230):
        z = -46+.4*j
        yield 'board',block(-46,46,-.22,0,z,z+.4)
    for i in range(-2,3):
        for j in range(-2,3):
            ring = abs(i)+abs(j)
            if ring<=2:
                yield from place(sun((27,20,15)[ring],(2,4,5.8)[ring],
                                     ('ruby','jade','ochre')[ring]),18.5*i,18.5*j)
