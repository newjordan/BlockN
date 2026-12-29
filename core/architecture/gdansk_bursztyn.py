"""Imagined Motława amber bourse: five projecting treadwheel cranes. Y up, m."""
from math import pi, tan, cos, sin
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock

PITCH = pi/8


def felloe(draw=.08):
    """One bent oak sector between scarf centres. Back tongue left, face right."""
    end = {1.58:-.42,1.89:-.11,2.11:.11,2.42:.42}
    m = cut_stock([-.42,-.11,.11,.42,1,1.58,1.89,2.11,2.42],
                  [5,5.18,5.42,5.6],[-.24,0,.24],
                  lambda i,j,k: (3<=i<=4 or (i<3 and not k or i>4 and k)
                                  and not (i in (1,6) and j==1)))
    for p in m.vertices:
        x,y,z = p
        if x==1:
            p[0] = y*tan(PITCH/2)
            continue
        if x>1:
            x = end[x]
        if abs(x)==.11:
            x *= 1+draw*z/.11
        if p[0]>1:
            p[:2] = cos(PITCH)*x+sin(PITCH)*y,cos(PITCH)*y-sin(PITCH)*x
        else:
            p[0] = x
    yield 'felloe',m
    w = block(-.11,.11,5.18,5.42,-.39,.39)
    w.vertices[:,0] *= 1+draw*w.vertices[:,2]/.11
    yield 'wedge',w


def wheel():
    for side in (-1,1):
        for i in range(16):
            angle = (i+.5*(side<0))*PITCH
            rot = rotation_matrix(angle,[0,0,1])
            for role,m in felloe():
                yield role,m.apply_transform(rot).apply_translation([0,0,side*1.6])
            x = side*.64
            yield 'spoke',block(x-.14,x+.14,.38,5,-.15,.15).apply_transform(rot).apply_translation([0,0,side*1.6])
        yield 'hub',rod((0,0,side*1.23),(0,0,side*1.97),1.02)
    for i in range(96):
        yield 'tread',block(-.16,.16,5.15,5.36,-1.36,1.36).apply_transform(rotation_matrix(i*pi/48,[0,0,1]))


def crane(h):
    for role,m in wheel():
        yield role,m.apply_translation([0,h,7])
    yield 'shaft',rod((0,h,-3),(0,h,10),.39)
    yield 'drum',rod((0,h,-1),(0,h,2),.84)
    for z in (-2,4,9.6):
        yield 'post',block(-.48,.48,0,h-.39,z-.44,z+.44)
        for s in (-1,1):
            yield 'brace',rod((s*4,0,z),(0,h-1,z),.25)
    for s in (-1,1):
        x = .84+s*.58
        yield 'boom',block(x-.23,x+.23,h+6.5,h+7,-5,17)
        yield 'brace',rod((s*6.4,h-3,4),(s*6.4,h+6.5,16),.25)
        yield 'boom',rod((s*6.4,h+6.5,16),(x,h+6.5,16),.28)
    for z in (0,16):
        yield 'sheave',rod((.49,h+6.8,z),(1.19,h+6.8,z),.58)
    for a,b in [((.84,h,-.58),(.84,h+6.8,-.58)),((.84,h+7.38,0),(.84,h+7.38,16)),
                ((.84,h+6.8,16.58),(.84,5,16.58))]:
        yield 'rope',rod(a,b,.075)
    for i in range(10):
        yield 'amber',block(-.6,2.28,3+i*.2,3.19+i*.2,15.5,17.66)


def hall(n):
    H = 5*n
    yield 'ishi',block(-11,11,-1,0,-20,12)
    yield from crane(H-9)
    for j in range(n):
        y = 5*j
        for k in range(60):
            z = -19+k*.3
            yield 'board',block(-10,10,y,y+.2,z,z+.29)
        for s in (-1,1):
            for i in range(6):
                x = i*4-10
                z = 4*i-18
                if s==1:
                    yield 'post',block(x-.18,x+.18,y,y+5,3.8,4.2)
                yield 'post',block(s*10-.2,s*10+.2,y,y+5,z-.2,z+.2)
                if i<5:
                    if s==1:
                        yield 'plaster',block(x+.18,x+3.82,y+.2,y+4.8,3.68,3.8)
                    if s==1:
                        yield 'brace',rod((x,y,4.2),(x+4,y+5,4.2),.12)
                    yield 'brace',rod((s*10,y,z),(s*10,y+5,z+4),.15)
                    yield 'panel',block(s*10-.04,s*10+.04,y+.2,y+4.8,z+.2,z+3.8)
                    if s==1:
                        yield 'panel',block(x+.7,x+3.3,y+1.5,y+4.3,3.8,4.25)
                    for a in range(6):
                        for b in range(5):
                            u = x+.8+a*.4
                            v = y+1.6+b*.52
                            if s==1:
                                yield 'glass',block(u,u+.35,v,v+.46,4.24,4.32)
                            yield 'glass',block(s*10-.06,s*10+.06,v,v+.46,z+u-x,z+u-x+.35)
            yield 'sill',block(-10.4,10.4,y+4.6,y+5,4,4.5) if s==1 else block(-10,10,y+4.6,y+5,-19,-18.5)
    for s in (-1,1):
        for i in range(11):
            x = s*(i+.5)
            top = H+16-i*1.4
            yield 'gable',block(x-.5,x+.5,H,top,4,4.6)
            yield 'gold',block(x-.56,x+.56,top,top+.23,3.9,4.7)
            yield 'pier',block(x-.12,x+.12,H,top,4.6,4.86)
        for k in range(12):
            z = 4-2*k
            yield 'rafter',rod((s*10.7,H,z),(0,H+15,z),.19)
            yield 'tie',rod((0,H,z),(s*10.7,H,z),.22)
        for i in range(40):
            x = i*.27
            for k in range(56):
                z = -20+k*.43
                m = block(x,x+.27,H+15,H+15.15,z,z+.425)
                m.vertices[:,1] -= 1.4*m.vertices[:,0]
                yield 'tile',m.apply_transform(rotation_matrix((1-s)*pi/2,[0,1,0],[0,0,-8]))
    yield 'ridge',block(-.21,.21,H+15,H+15.4,-20,4)
    yield 'gold',rod((0,H+16,4.3),(0,H+20,4.3),.16)


def members():
    for i in range(-2,3):
        for role,m in hall(7-abs(i)):
            yield role,m.apply_translation([22*i,0,0])
