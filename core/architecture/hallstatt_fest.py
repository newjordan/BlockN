"""Hallstatt Fest: imagined larch procession church, metres, Y up.
Seven stepped nave roofs; opposed rakes prevent common pin withdrawal.
"""
from math import cos, sin, pi
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock, brace


def shoe():
    """Forked hammer head with a two-depth central housing. Local X outboard."""
    xs = [-1,-.8,-.56,-.4,.4,.56,.8,1,5.5]
    ys = [-1.6,-1.2,-.86,-.64,0,.64]
    zs = [-.6,-.24,.24,.6]
    for role in ('hammer','foot'):
        def keep(i,j,k):
            if i in (1,5) and j==2:
                return False
            if j==4:
                return role=='foot' and i<7
            tongue = k==1 and i<7 and (j>0 or i==3)
            return tongue==(role=='foot')
        m = cut_stock(xs,ys,zs,keep)
        x,y,z = m.vertices.T
        for sign in (-1,1):
            mask = (x*sign>=.56)&(x*sign<=.8)&(y>=-.86)&(y<=-.64)
            y[mask] += sign*.32*z[mask]
        yield role,m
    for s in (-1,1):
        m = block(-.12,.12,-.86,-.64,-.88,.88)
        m.vertices[:,0] += s*.68
        m.vertices[:,1] += s*.32*m.vertices[:,2]
        yield 'pin',m


def height(i):
    return 14+4*(3-abs(i))


def frame(h,z):
    for s in (-1,1):
        for role,m in shoe():
            yield role,m.apply_scale([s,1,1]).apply_translation([10*s,h,z])
        yield 'pad',block(15*s-.9,15*s+.9,0,.7,z-.9,z+.9)
        yield 'mast',rod((15*s,.7,z),(15*s,h-1.6,z),.5)
        for j in range(3):
            yield 'knee',brace(15*s,h-8+j,z+(j-1)*.32,-s*(5-j),6.4-j)
        for j in range(10):
            u = .75+j*1.5
            start = 9.19+j*.18
            yield 'ray',brace(s*start,h+.64,z,s*(u-start),17-u-.64-.45)
        m = block(0,16,-.45,0,z-.35,z+.35)
        m.vertices[:,1] += h+17-m.vertices[:,0]
        yield 'rafter',m.apply_scale([s,1,1])
        yield 'post',rod((15*s,h,z),(15*s,h+2,z),.38)
        yield 'drop',rod((10*s,h-3,z),(10*s,h-1.6,z),.28)
    yield 'chain',rod((0,9,z),(0,h+17,z),.045)
    yield 'lamp',rod((0,7,z),(0,9,z),.69)


def bay(i):
    h,c = height(i),16*i
    for d in range(-6,7,3):
        yield from frame(h,c+d)
    for s in (-1,1):
        for j in range(34):
            a = j/2
            for k in range(40):
                z = c-8+k*.4
                m = block(a,a+.5,0,.25,z,z+.4)
                m.vertices[:,1] += h+17-m.vertices[:,0]
                yield ('patina','sea','patina','slate')[(j+k//5)%4],m.apply_scale([s,1,1])
            if j%3==0:
                yield 'purlin',rod((s*a,h+16.84-a,c-8),(s*a,h+16.84-a,c+8),.16)
        x = s*15.68
        for k in range(64):
            z = c-8+k/4
            yield 'board',block(x-.12,x+.12,.3,4,z,z+.25)
            yield ('ruby','sky','amber','sky')[k%4],block(x-.07,x+.07,4,h+1,z,z+.25)
            yield 'sill',block(x-.16,x+.16,4,h+1,z,z+.045)
        for y in (4,h-1.2):
            yield 'rail',block(x-.24,x+.24,y-.2,y+.2,c-8,c+8)
        for row in range(12):
            z = c-7.4+row*1.3
            for j in range(14):
                u = s*(3.3+j*.72)
                yield 'seat',block(u-.36,u+.36,.3,.85,z,z+.6)
                yield 'back',block(u-.36,u+.36,.85,1.6,z,z+.12)
    # Gilt carrying poles and pyramidal stacks of white salt loaves.
    for x in (-.8,.8):
        yield 'gold',rod((x,1.24,c-3),(x,1.24,c+3),.1)
        for z in (c-1,c+1):
            yield 'rail',block(x-.14,x+.14,.3,1.14,z-.14,z+.14)
    yield 'red',block(-1.3,1.3,1.34,1.62,c-1.3,c+1.3)
    for n in range(1,9):
        for a in range(n):
            for b in range(n):
                x,z,y = .3*(a-n/2),c+.3*(b-n/2),1.62+(8-n)*.3
                yield 'salt',block(x,x+.29,y,y+.3,z,z+.29)
    for j in range(100):
        x = -16+j*.32
        yield 'runner' if abs(x+.16)<2.6 else 'floor',block(x,x+.32,0,.3,c-8,c+8)
    yield 'ridge',block(-.35,.35,h+17,h+17.6,c-8,c+8)
    for s in (-1,1):
        if abs(i+s)<=3 and height(i+s)>h:
            continue
        z = c+8*s
        for j in range(-64,64):
            m = block(j/4,(j+1)/4,0,1,z-.12,z+.12)
            x,y,_ = m.vertices.T
            top = y>0
            y[top] = h+17-abs(x[top])
            y[~top] = h+13-abs(x[~top]) if abs(i+s)<=3 else (7 if abs(j+.5)<12 else 0)
            yield ('red','board','red','rail')[j%4],m
        if abs(i+s)>3:
            for j in range(48):
                t = j*pi/24
                a,b = cos(t),sin(t)
                yield 'gold',rod((0,17,z+s*.31),(7*a,17+7*b,z+s*.31),.09)
                for r in (3,5,7):
                    yield 'amber' if j%2 else 'sky',rod((r*a,17+r*b,z),(r*a,17+r*b,z+s*.24),r*.06)
            yield 'gold',rod((0,17,z),(0,17,z+s*.7),1.45)
            yield 'gold',block(-4,4,7,7.5,z-.5,z+.5)


def lantern():
    for s in (-1,1):
        for t in (-1,1):
            yield 'mast',rod((5*s,0,5*t),(5*s,56,5*t),.51)
    for q in range(4):
        def face():
            for j in range(32):
                x = j/3.2-5
                yield 'amber' if j%2 else 'red',block(x,x+.3125,38 if q%2 else 43-max(abs(x),abs(x+.3125)),56,-5.1,-4.9)
            for y in (44,55):
                yield 'gold',block(-5.6,5.6,y,y+.5,-5.6,-4.6)
            for j in range(36):
                for k in range(20):
                    m = block(k/10-1,(k+1)/10-1,j,j+1,-.22,0)
                    x,y,z = m.vertices.T
                    r = 6.2-y/6
                    x *= r
                    z -= r
                    y[:] = 55+.65*y
                    yield 'sea' if j%3 else 'patina',m
        yield from place(face(),0,0,q)
    yield 'gold',rod((0,78,0),(0,85,0),.33)
    yield 'gold',block(-2,2,82,82.5,-.28,.28)


def members():
    for i in range(-3,4):
        yield from bay(i)
    yield from lantern()
