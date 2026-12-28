"""Zaan smock sawmill study. Two staggered through-stocks in one oak head."""
import numpy as np
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def head():
    a = [-1.2,-.8,-.6,-.4,.4,.6,.8,1.2]
    z = [0,.6,.9,1.1,1.4,2,2.3,2.5,2.8,4]
    def wood(i,j,k):
        if 1<=k<=3:
            return j!=3 and not (k==2 and i in (1,5))
        if 5<=k<=7:
            return i!=3 and not (k==6 and j in (1,5))
        return True
    yield 'head',cut_stock(a,a,z,wood)
    for n in range(2):
        turn = rotation_matrix(n*np.pi/2,[0,0,1])
        turn[2,3] = n*1.4
        stock = cut_stock([-18,*a[1:-1],18],[-.4,.4],z[1:5],
                          lambda i,j,k: k!=1 or i not in (1,5))
        yield 'stock',stock.apply_transform(turn)
        for x in (-.7,.7):
            yield 'peg',block(x-.1,x+.1,-1.45,1.45,.9,1.1).apply_transform(turn)


def rotor(angle):
    turn = rotation_matrix(angle,[0,0,1])
    turn[:3,3] = [0,30,-11]
    for role,m in head():
        yield role,m.apply_transform(turn)
    for n in range(4):
        mat = turn @ rotation_matrix(n*np.pi/2,[0,0,1])
        mat[2,3] += 1.4*(n%2)
        for x in np.linspace(3,17.9,31):
            yield 'whip',block(x-.06,x+.06,-1,3.6,.48,.6).apply_transform(mat)
        for y in np.linspace(-.94,3.54,9):
            yield 'lath',block(2.94,17.96,y-.06,y+.06,.38,.48).apply_transform(mat)
        yield 'linen',block(7,17.96,1,3.6,.6,.64).apply_transform(mat)
        yield 'red',block(2.94,17.96,-1,-.84,.3,.38).apply_transform(mat)


def tower():
    # Each face is developed on a tangent plane; clip each course to the arrises.
    for i in range(8):
        turn = rotation_matrix(i*np.pi/4,[0,1,0])
        def panel(role,y,h,r,pitch,d,u=-1,v=1):
            m = block(u,v,y,y+h,0,d)
            x,b,z = m.vertices.T
            z += r-pitch*(b-y)
            x *= z*np.tan(np.pi/8)
            return role,m.apply_transform(turn)
        for y,r,p,n in [(10,8,.16,88),(32,5.25,.84,20)]:
            for j in range(n):
                for k in range(10):
                    if i==4 and y==10 and j>=74 and 2<=k<=7:
                        continue
                    role = 'reed' if y==10 else 'cap'
                    yield panel(role,y+j/4,.248,r-p*j/4,p,.11,k/5-1,k/5-.802)
        for y,r in [(10,8),(17,6.88),(24,5.76),(32,4.48),(37,1.05)]:
            yield panel('fascia',y,.32,r,0,.32)
        for y in (10,17,24):
            yield panel('tie',y,.42,8-.16*(y-10)-.65,.16,.65)
        yield panel('mast',10,22,7.35,.16,.65,.76,1)
        yield panel('deck',9.6,.4,7.8,0,3.2)
        for k in range(12):
            yield panel('rail',10,1.35,10.8,0,.14,k/6-1,k/6-.97)
        yield panel('fascia',11.35,.15,10.75,0,.25)
        yield 'brace',rod([0,6,7],[0,9.6,10.6],.21).apply_transform(turn)
    yield "cap",rod([0,37,0],[0,37.4,0],1.5)
    yield 'shaft',rod([0,30,-7],[0,30,4],.79)
    for z in (-3,3):
        yield 'bearer',block(-2,2,28.6,29.21,z-.4,z+.4)
        for x in (-1.65,1.65):
            yield 'mast',block(x-.3,x+.3,10,28.6,z-.35,z+.35)


def gang(x):
    for z in (-2,2):
        yield 'hanger',rod([x,6.6,z],[x,8,z],.12)
        yield 'oak',block(x-.24,x+.24,1.9,6.1,z-.21,z+.21)
    for y in (1.4,6.1):
        yield 'red',block(x-.31,x+.31,y,y+.5,-2.35,2.35)
    for z in np.linspace(-1.5,1.5,17):
        yield 'blade',block(x-.14,x+.14,1.9,6.1,z-.018,z+.018)
        for j in range(32):
            y = 1.95+j*.125
            m = block(x-.23,x-.14,y,y+.055,z-.017,z+.017)
            m.vertices[:,1] += .45*(m.vertices[:,0]-x+.14)
            yield 'tooth',m
    yield 'log',rod([x-5,3.2,0],[x-.24,3.2,0],1.17)
    for t in range(1,6):
        yield 'roller',rod([x-t,1.78,-2],[x-t,1.78,2],.25)
    for z in (-1.8,1.8):
        yield 'bed',block(x-5.5,x-.4,1.15,1.53,z-.16,z+.16)


def members(angle=.57):
    yield from rotor(angle)
    yield from tower()
    for x in range(-36,37,4):
        yield 'tie',block(x-.35,x+.35,8,8.6,-7.5,7.5)
        for z in (-7,7):
            yield 'ishi',block(x-.6,x+.6,-1,1.15,z-.6,z+.6)
            yield 'mast',block(x-.35,x+.35,1.15,8,z-.35,z+.35)
            for s in (-1,1):
                if abs(x+s)<=36:
                    yield 'brace',rod([x,5.9,z],[x+1.8*s,8,z],.18)
    for x in (-24,-12,0,12,24):
        yield from gang(x)
    for i in range(45):
        yield "deck",block(-9+i*.4,-8.604+i*.4,9.8,10,-9,9)
    for i in range(180):
        x = -36+i*.4
        yield 'board',block(x,x+.397,.85,1.15,-8,8)
    for z in range(-7,8,2):
        yield 'sill',block(-36,36,.3,.85,z-.28,z+.28)
        yield 'tie',block(-9,9,8.6,9.8,z-.32,z+.32)
    for s in (-1,1):
        for j in range(26):
            for x in range(-36,36,4):
                if j in range(9,20) and (x//4)%3!=0:
                    continue
                yield 'green',block(x,x+4,1.15+j*.26,1.406+j*.26,7.35*s-.07,7.35*s+.07)
        for i in range(72):
            x = s*(9+i*.38)
            for j in range(64):
                z = -8+j*.25
                yield slope('tile' if j%5 else 'rust',x,x+.377,z,z+.247,
                            lambda x,z: 12.1-.46*abs(z),.14)
        for x in range(9,37):
            for z in (-8,0):
                yield slope('rafter',s*x-.1,s*x+.1,z,z+8,lambda x,z:11.82-.46*abs(z),.28)
        yield 'ridge',block(min(9*s,37*s),max(9*s,37*s),12.2,12.5,-.24,.24)
        for j in range(13):
            w = (3.48-j*.26)/.46
            yield 'green',block(36*s-.11,36*s+.11,8.6+j*.26,8.85+j*.26,-w,w)
