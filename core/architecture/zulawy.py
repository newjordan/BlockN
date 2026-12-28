"""Żuławy-inspired guild palace. Imagined five risalits and a common long hall, metres Y up."""
from math import pi
from .hida_school import rotation
from .kigumi import block
from .woolhall import cut_stock


TURN = [[0,-1,0,5],[-1,0,0,5],[0,0,1,0],[0,0,0,1]]


def socket(low):
    """Two blind pockets with one tapered cross-key piercing both tongues."""
    x = [-.36,-.3,-.2,-.1,0]
    z = [-.32,-.21,-.07,.07,.21,.32]
    y = [low,3.2,3.34,3.46,3.6,5]
    yield 'stock',cut_stock(x,y,z,lambda i,j,k: not (
        i>0 and 1<=j<=3 and k in (1,3) or i==2 and j==2))
    for k in (1,3):
        yield 'tongue',cut_stock(x[1:],y[1:-1],z[k:k+2],lambda i,j,h: (i,j)!=(1,1))
    yield 'key',block(-.2,-.1,3.34,3.46,-.45,.45)


def knee():
    for upper in (False,True):
        for role,m in socket(2.86 if upper else 0):
            v = m.vertices
            lip = v[:,1]==3.46
            v[lip,1] += .12*v[lip,2]
            if upper:
                m.apply_transform(TURN)
            yield ('lintel' if upper and role=='stock' else role),m
    # The two square-cut shoulders are mirror images about x+y=5.
    m = block(0,1,3.2,3.6,-.26,.26)
    tip = m.vertices[:,0]>0
    m.vertices[tip,0] = 5-m.vertices[tip,1]
    m.vertices[tip,1] = 5
    yield 'brace',m


def panel():
    """Five metre framed lights with louvred aprons and lozenge infill."""
    yield 'stud',block(-.16,.16,0,4.6,-.21,.21)
    yield 'sill',block(-.16,4.84,4.6,5,-.22,.22)
    for a,b in [(.16,1.45),(3.55,4.84)]:
        yield 'plaster',block(a,b,0,4.6,.1,.18)
        for j in range(2):
            m = block(a,b,0,.31,-.12,.1)
            m.vertices[:,1] += 2.145*j+1.41*(m.vertices[:,0]-a)
            yield 'strut',m
    for x in (1.45,3.35):
        yield 'stud',block(x,x+.2,0,4.6,-.16,.16)
    for i in range(7):
        yield 'apron',block(1.65,3.35,i*.17,(i+1)*.17,-.08,.08)
    for i in range(1,6):
        x = 1.65+i*1.7/6
        yield 'renji',block(x-.03,x+.03,1.19,4.6,-.07,.07)
    for i in range(8):
        yield 'renji',block(1.65,3.35,1.2+i*.43,1.26+i*.43,.07,.12)


def hall(n,levels):
    end = 5*n
    joint = list(knee())
    for z in range(0,end+1,5):
        for x in range(-10,10,5):
            for s in (1,-1):
                for role,m in joint:
                    yield role,m.copy().apply_transform(rotation(0 if s==1 else pi)).apply_translation([x+2.5-s*2.14,0,z])
        for x in range(-10,11,5):
            yield 'cap',block(x-.36,x+.36,5,5.36,z-.32,z+.32)
    lights = list(panel())
    for k in range(levels):
        y = 5.36+k*5.52
        for i in range(80):
            x = -10+i/4
            yield 'board',block(x,x+.25,y,y+.16,-.32,end+.32)
        for z in range(0,end+1,5):
            yield 'tie',block(-10.24,10.24,y+5.16,y+5.52,z-.18,z+.18)
        for s in (-1,1):
            for i in range(n):
                for role,m in lights:
                    yield role,m.copy().apply_transform(rotation(s*pi/2)).apply_translation([10*s,y+.16,5*i+(5 if s<0 else 0)])
            for i in range(4):
                for role,m in lights:
                    yield role,m.copy().apply_transform(rotation(pi if s==1 else 0)).apply_translation([s*(10-i*5),y+.16,end if s==1 else 0])
    top = 5.36+levels*5.52
    for z in range(0,end+1,5):
        yield 'king',block(-.2,.2,top,top+10,z-.16,z+.16)
        yield 'collar',block(-5,5,top+4.7,top+5,z+.16,z+.38)
        for s in (-1,1):
            m = block(0,11,top+10,top+10.4,z-.16,z+.16)
            m.vertices[:,1] -= m.vertices[:,0]
            yield 'rafter',m.apply_transform(rotation(0 if s==1 else pi)).apply_translation([0,0,0 if s==1 else 2*z])
    for z in (0,end):
        for i in range(-40,40):
            x = i/4
            h = 10-abs(x+.125)
            yield 'gable' if i%5 else 'stud',block(x,x+.25,top,top+h,z-.26,z-.16)
        yield 'finial',block(-.12,.12,top+10,top+12,z-.12,z+.12)
    for s in (-1,1):
        for i in range(33):
            for j in range(10*n+4):
                z = j*.5-1
                m = block(i/3,(i+1)/3,top+10.4,top+10.55,z,z+.5)
                m.vertices[:,1] -= m.vertices[:,0]
                yield 'ridge' if i==0 else 'kawara',m.apply_transform(rotation(0 if s==1 else pi)).apply_translation([0,0,0 if s==1 else end])


def members():
    yield 'ishi',block(-66,66,-1,0,-48,26)
    for role,m in hall(24,4):
        yield role,m.apply_transform(rotation(-pi/2)).apply_translation([-60,0,12])
    for i in range(-2,3):
        n = (9,6,8)[abs(i)]
        for role,m in hall(n,3 if not i else 2):
            yield role,m.apply_translation([25*i,0,-5*n])
