"""Saxon refuge granaries inspired by Prejmer; conjectural square timber court."""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import brace, cut_stock
from .surdesti import needle, shake


def corbel(draw=.012):
    """As-seated drawbore: peg bends toward the shoulder between the cheeks."""
    xs = [-.36,-.16,.16,.36]
    ys = [-3.5,-.8,-.72,-.56,-.44,-.28,-.2,0]
    zs = [-.36,-.06,.06,.36]
    post = cut_stock(xs,ys,zs,lambda i,j,k: not (i==1 and 2<=j<=4 or j==3 and k==1))
    nose = cut_stock(xs,ys[1:-1],[-2.2,*zs,.58],lambda i,j,k: k==0 or
                     (i==1 and 1<=j<=3 and not (j==2 and k==2)))
    peg = cut_stock([-.5,*xs,.5],ys[3:5],zs[1:3],lambda *_: True)
    for role,m in [('jamb',post),('nose',nose),('peg',peg)]:
        x,y,z = m.vertices.T
        z[(abs(x)<.2)&(abs(z)<.1)] -= draw
        yield role,m


def chamber(x,y,gate):
    def piece(role,a,b,c,d,e,f):
        return role,block(x+a,x+b,y+c,y+d,e,f)
    for i in range(16):
        yield piece('board',i/4,(i+1)/4,-.2,0,18,27)
    yield piece('rib',0,4,2.7,3.3,19.92,20.14)
    yield piece('rib',0,4,2.96,3.3,26.7,27.15)
    yield piece('oak',-.16,.16,0,2.96,26.7,27.15)
    for i in range(12):
        h = .245*i
        yield piece('log',-.08,.08,h,h+.245,20.36,26.75)
        if not gate:
            for a,b in ((0,1.87),(2.13,4)) if 5<=i<10 else ((0,4),):
                yield piece('log',a,b,h,h+.245,26.8,27)
    if gate:
        return
    for a,b in ((.36,1.4),(2.6,3.64)):
        yield piece('plaster',a,b,0,2.7,20,20.14)
        yield 'rib',brace(x+a,.1+y,19.96,b-a,2.5)
    yield piece('plaster',1.4,2.6,2.2,2.7,20,20.14)
    for i in range(6):
        yield piece('door',1.4+i*.2,1.596+i*.2,0,2.2,19.98,20.09)
    for h in (.32,1.86):
        yield piece('iron',1.4,2.45,h,h+.09,19.92,19.98)
    yield piece('gold',2.4,2.51,1,1.16,19.85,19.98)
    for i in range(4):
        yield piece('bin',.3,3.7,0,1.2,22+i,22.09+i)
    for a in (.3,1.95,3.6):
        yield piece('bin',a,a+.1,0,1.2,22,25)


def tower():
    for x in (20.2,26.8):
        for z in (20.2,26.8):
            yield 'oak',block(x-.2,x+.2,0,21,z-.2,z+.2)
    for j in range(6):
        y = j*3.5
        yield 'board',block(20,27,y-.2,y,20,21.75)
        yield 'board',block(20,27,y+1.55,y+1.75,25.25,27)
        for s in (0,1):
            x = 20.5+3*s
            for i in range(10):
                h = y+1.75*s+.175*i
                z = 21.75+.35*(9-i if s else i)
                yield 'tread',block(x,x+3,h,h+.175,z,z+.35)
            for a in (x+.12,x+2.88):
                m = block(a-.11,a+.11,y+1.75*s-.26,y+1.75*s,21.75,25.25)
                m.vertices[:,1] += (25.25-m.vertices[:,2] if s else m.vertices[:,2]-21.75)*.5
                yield 'string',m
        for angle in range(4):
            t = rotation_matrix(angle*pi/2,[0,1,0],[23.5,0,23.5])
            for i in range(7):
                if angle in (0,1) or j>=4:
                    yield 'wine',block(20+i,21+i,y,y+1.2,26.9,27.1).apply_transform(t)
                    yield 'gold',brace(20+i,y,27.13,1,1.2).apply_transform(t)
            yield 'rib',block(20,27,y+3.15,y+3.5,26.8,27.2).apply_transform(t)
    yield 'board',block(20,27,20.8,21,20,21.75)
    yield from needle(23.5,23.5,21,4.6,13,24,14)


def wing(entry):
    joint = list(corbel())
    for j in range(4):
        y = j*3.5
        yield 'board',block(18,24,y-.2,y,18,20)
        for a in (-20,18):
            yield 'board',block(a,a+2,y-.2,y,20,27)
            yield 'log',block(a,a+2,y,y+3.3,26.8,27)
        yield 'log',block(17.92,18.08,y,y+3.3,20.36,26.8)
        for x in range(-18,19,4):
            if j:
                for role,m in joint:
                    yield role,m.copy().apply_translation((x,y,20))
            if x<18:
                yield from chamber(x,y,entry and j==0 and x==-2)
                if j:
                    yield 'rail',block(x,x+4,y+1,y+1.14,18,18.16)
                    for i in range(12):
                        a = x+i/3
                        yield 'oak',block(a,a+.09,y,y+1,18.04,18.13)
            if j==3:
                yield 'jambtop',block(x-.36,x+.36,y,14,19.64,20.36)
    for i in range(-18,19):
        yield 'tie',block(i-.1,i+.1,13.8,14.1,17.5,27.5)
        for s in (-1,1):
            m = block(i-.1,i+.1,14,14.26,0,5)
            m.vertices[:,1] += 5-m.vertices[:,2]
            m.vertices[:,2] += 22.5 if s>0 else -22.5
            if s<0:
                m.apply_transform(rotation_matrix(pi,[0,1,0]))
            yield 'rafter',m
    for i in range(100):
        x = i*.4-20
        for j in range(40):
            z = 17.5+j*.25
            m = block(x,x+.4,19.26,19.37+.018*(j%2),z,z+.25)
            m.vertices[:,1] -= abs(m.vertices[:,2]-22.5)
            # Mitre the inside corner against the next roof.
            m.vertices[:,0] += m.vertices[:,0]/20*(np.minimum(m.vertices[:,2],20)-20)
            yield shake(i,j),m
    yield from tower()


def members():
    for i in range(4):
        t = rotation_matrix(i*pi/2,[0,1,0])
        for role,m in wing(i==2):
            yield role,m.apply_transform(t)
