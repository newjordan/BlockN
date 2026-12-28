"""Inamura: conceptual coastal refuge, four square circuits up to a sky hall.
Geometry study only, not a tsunami resistance or evacuation design.
"""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock, brace


def landing_joint(height):
    """Through shoulder at x=.4. Installed oak pin bends 20 mm toward shoulder
    inside the tongue; the post cheeks are bored straight. Deck datum y=0.
    """
    xs = [-.4,-.07,.07,.4]
    ys = [-.86,-.6,-.46,-.2]
    zs = [-.16,-.06,.06,.16]
    post = cut_stock(xs,[-height,*ys,0],[-.4,*zs,.4],
                     lambda i,j,k: j in (0,4) or (k in (0,4) and (i,j)!=(1,2)))
    arm = cut_stock([-.49,-.07,.07,.4,4.5],ys,[-.28,*zs,.28],
                    lambda i,j,k: i==3 or (1<=k<=3 and (i,j)!=(1,1)))
    pin = cut_stock(xs[1:3],ys[1:3],[-.54,-.4,*zs,.4,.54],lambda *p: True)
    for mesh in (arm,pin):
        x,_,z = mesh.vertices.T
        x += .02*np.clip((.16-abs(z))/.1,0,1)*(abs(x)<.1)
    yield 'pier',post
    yield 'arm',arm
    yield 'peg',pin


def flight(rise):
    def slope(a,b,c,d,e,f):
        m = block(a,b,c,d,e,f)
        m.vertices[:,1] += rise*(m.vertices[:,0]+10)/20
        return m
    for j in range(100):
        x = j*.2-10
        yield 'tread',slope(x,x+.2,-.2,0,-15,-10)
    for z in np.linspace(-14.7,-10.3,6):
        yield 'stringer',slope(-10,10,-.68,-.2,z-.13,z+.13)
    for z in (-14.9,-10.1):
        for i in range(100):
            x = i*.2-9.9
            yield 'rail',slope(x-.035,x+.035,0,1.1,z-.04,z+.04)
        for y in (.2,1.1):
            yield 'nuki',slope(-10,10,y,y+.12,z-.09,z+.09)
    for x in (-8,-4,0,4,8):
        yield 'tie',slope(x-.22,x+.22,-1.04,-.68,-15.65,-9.35)


def landing(height):
    for z in (-14.5,-10.5):
        for role,m in landing_joint(height):
            yield role,m.apply_translation([10.5,0,z])
    for i in range(25):
        x = 10+.2*i
        if i<5:
            yield 'board',block(x,x+.2,-.2,0,-14,-11)
            if i in (0,4):
                a = 10 if i==0 else 10.9
                for z in (-14.5,-10.5):
                    yield 'board',block(a,a+.1,-.2,0,z-.4,z+.4)
            for z in (-14.5,-10.5):
                yield 'board',block(x,x+.2,-.2,0,z-.5,z-.4)
                yield 'board',block(x,x+.2,-.2,0,z+.4,z+.5)
        else:
            yield 'board',block(x,x+.2,-.2,0,-15,-10)
    for i in range(25):
        u = 10.1+.2*i
        yield 'rail',block(u-.04,u+.04,0,1.1,-14.94,-14.86)
        yield 'rail',block(14.86,14.94,0,1.1,-u-.04,-u+.04)
    yield 'nuki',block(10,15,1.1,1.22,-15,-14.8)
    yield 'nuki',block(14.8,15,1.1,1.22,-14.8,-10)


def canopy():
    for x in range(-8,8,4):
        yield 'post',block(x-.29,x+.29,25,30,-8.29,-7.71)
        for i in range(3):
            w = .58+.55*i
            y = 30+i*.4
            yield 'dou',block(x-.32,x+.32,y,y+.16,-8.32,-7.68)
            yield 'gong',block(x-w,x+w,y+.16,y+.4,-8.24,-7.76)
    yield 'tie',block(-10,10,31.2,31.6,-8.3,-7.7)
    for i in range(96):
        for j in range(32):
            for rib in range(1+(i%3==1)):
                m = block(i,i+1,-.32 if rib else 0,0 if rib else .16,j,j+1)
                x,y,z = m.vertices.T
                u = x/48-1
                r = 16-.48*z
                y += 31.92+4.8*((r-8)/8)**2*(r<8)+1.8*u**6*(np.maximum(r-8,0)/8)**2
                x[:] = u*r
                z[:] = -r
                yield ('rib' if rib else 'kawara'),m


def members():
    yield 'ishi',block(-17,17,-.5,0,-30,17)
    yield 'approach',block(-15,-10,0,1,-15,-10)
    ramp = block(-15,-10,0,1,-29,-15)
    top = ramp.vertices[:,1]>0
    ramp.vertices[top,1] = (ramp.vertices[top,2]+29.1)/14.1
    yield 'approach',ramp
    for side in range(4):
        turn = rotation_matrix(-side*pi/2,[0,1,0])
        def place(parts,y):
            for role,m in parts:
                yield role,m.apply_transform(turn).apply_translation([0,y,0])
        for level in range(4):
            y = 1+6*level+1.5*side
            yield from place(flight(1.5),y)
            yield from place(landing(6 if level else y+1.5),y+1.5)
        for x in (-8,-4,0,4,8):
            for z in (-15.4,-9.6):
                yield 'ishi',block(x-.45,x+.45,0,.3,z-.45,z+.45).apply_transform(turn)
                base = 1+side*1.5+.075*(x+10)-1.04
                for level in range(4):
                    h = base+6*level
                    foot = base+6*(level-1)+.36 if level else 0
                    if h>foot:
                        # Support below each flight, not through the walking surface.
                        yield 'pile',block(x-.2,x+.2,foot,h,z-.2,z+.2).apply_transform(turn)
                    if x<8 and h-foot>4:
                        yield 'brace',brace(x,foot,z,4,h-foot).apply_transform(turn)
        yield from place(canopy(),0)
    for x in range(-8,9,4):
        for z in range(-8,9,4):
            yield 'shinbashira',block(x-.35,x+.35,0,24.3,z-.35,z+.35)
            for y in (4,10,16,22):
                if x<8:
                    yield 'brace',brace(x,y-4,z,4,4).apply_translation([0,0,.47])
                if z<8:
                    m = brace(0,0,0,4,4).apply_transform(rotation_matrix(-pi/2,[0,1,0]))
                    yield 'brace',m.apply_translation([x-.47,y-4,z])
        yield 'tie',block(x-.25,x+.25,24.3,24.8,-10,10)
    for i in range(80):
        x = i*.25-10
        yield 'board',block(x,x+.25,24.8,25,-10,10)
    # Level link from last bend into hall, omit inward railing.
    for role,m in flight(0):
        if role in ('rail','nuki') and m.centroid[2]>-11:
            continue
        yield role,m.apply_translation([0,25,0])
    for x in (-8,-4,0,4,8):
        for z in (-15.4,-9.6):
            yield "pile",block(x-.2,x+.2,18.32+.075*(x+10),23.96,z-.2,z+.2)
    for side in range(1,4):
        turn = rotation_matrix(-side*pi/2,[0,1,0])
        for j in range(100):
            x = -9.9+.2*j
            yield "rail",block(x-.04,x+.04,25,26.1,-9.92,-9.84).apply_transform(turn)
        yield "nuki",block(-10,10,26.1,26.22,-9.98,-9.78).apply_transform(turn)
    for j in range(25):
        z = -14.9+.2*j
        yield "rail",block(9.84,9.92,25,26.1,z-.04,z+.04)
    yield "nuki",block(9.78,9.98,26.1,26.22,-15,-10)
    for i,w in enumerate((.68,1,.79,.55,.37,.21,.11)):
        yield 'gold',block(-w,w,36+.4*i,36.4+.4*i,-w,w)
