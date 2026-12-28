"""Røros-inspired copper amphitheatre. Invented shaking tables; metres, Y up."""
from math import pi, sin, cos
import trimesh
from .hida_school import rotation, sector
from .kigumi import block
from .shinchi import eye
from .stave import _round_stock as rod
from .woolhall import cut_stock

BAY = pi/21


def bearing():
    """Pendant tenon into pile head. Draw the widening key toward positive Z."""
    xs = [-.45,-.25,-.09,.09,.25,.45]
    ys = [-1.62,-1.48,-1.29,-1.12,-.8,-.32]
    zs = [-.36,-.15,.15,.36]
    def mortise(i,j,k):
        return j>=1 and 1<=i<=3 and k==1
    def hole(i,j,k):
        return i==2 and j==2
    head = cut_stock(xs,ys,zs,lambda i,j,k:j<4 and not (mortise(i,j,k) or hole(i,j,k)))
    foot = cut_stock(xs,ys,zs,lambda i,j,k:(j==4 or mortise(i,j,k)) and not hole(i,j,k))
    for role,m in [('pilecap',head),('tenon',foot),('wedge',block(-.09,.09,-1.29,-1.12,-.56,.56))]:
        for p in m.vertices:
            if abs(p[0])==.09:
                p[0] *= 1+.7*p[2]
        yield role,m
    yield 'journal',eye(.72)


def table(tier,pitch):
    w = 1.1+.36*tier
    for s in (-1,1):
        z = s*(w+.36)
        for role,m in bearing():
            yield role,m.apply_translation([0,0,z])
        h = 4+3*tier
        yield 'post',block(-.39,.39,-h,-1.62,z-.31,z+.31)
        yield 'ishi',block(-.7,.7,-h-.5,-h,z-.5,z+.5)
        if tier<4:
            yield 'brace',rod([0,-3,z],[6,.5,z+s*.36],.12)
    yield 'axle',trimesh.creation.cylinder(.118,2*w+1.8,sections=24)
    turn = trimesh.transformations.rotation_matrix(pitch,[0,0,1])
    yield 'saddle',eye(2*w).apply_transform(turn)
    for z in (-w,w-.15):
        yield 'rim',block(-2.87,2.87,.32,.95,z,z+.15).apply_transform(turn)
    for x in (-2.77,2.77):
        yield 'crossbar',block(x-.1,x+.1,.38,.56,.15-w,w-.15).apply_transform(turn)
    for i in range(17):
        z = (i-8)*(w-.2)/8
        yield 'grizzly',block(-2.87,2.87,.56,.66,z-.05,z+.05).apply_transform(turn)
    for i in range(35):
        x = i*.16-2.72
        yield 'mesh',block(x-.024,x+.024,.66,.71,.15-w,w-.15).apply_transform(turn)


def lane(index):
    for t in range(5):
        for role,m in table(t,.39+.09*sin(index+t)):
            yield role,m.apply_translation([26+t*6,4+t*3,0])
    crown = 42+10*cos(index*pi/5)**8
    for r in (55,60,65):
        for s in (-1,1):
            z = s*(r*.07-.3)
            yield 'ishi',block(r-.8,r+.8,-.5,0,z-.7,z+.7)
            yield 'mast',block(r-.39,r+.39,0,30,z-.29,z+.29)
            for h in (7,17,27):
                yield 'knee',rod([r,h,z],[r,h+3,0],.21)
        for h in (10,20,30):
            yield 'tie',block(r-.29,r+.29,h,h+.48,-r*.071,r*.071)
        yield 'king',block(r-.29,r+.29,30.48,crown,-.27,.27)
        for s in (-1,1):
            yield 'principal',rod([r,30.48,s*r*.07],[r,crown,0],.27)
            yield 'strut',rod([r,31,0],[r,(31+crown)/2,s*r*.035],.17)
    for h in (10,20):
        for j in range(48):
            yield 'board',sector(54,66,h+.48,.17,BAY*(j/48-.5),BAY*((j+1)/48-.5))
        for j in range(32):
            yield 'pale',sector(54,54.22,h+.65,1.17,BAY*(j/32-.5),BAY*((j+.5)/32-.5))
        yield 'rail',sector(54,54.22,h+1.82,.14,-BAY/2,BAY/2)
    for j in range(32):
        a,b = BAY*(j/32-.5),BAY*((j+1)/32-.5)
        for k in range(20):
            r = 53+.7*k
            m = sector(r,r+.7,0,.19,a,b)
            for p in m.vertices:
                q = abs(p[2]/p[0])
                p[1] += crown-(crown-30.48)*q/.07
            yield 'kawara',m
    yield 'ridge',block(53,67,crown+.19,crown+.6,-.2,.2)
    yield 'spire',rod([54,crown+.6,0],[54,crown+4,0],.17)


def members():
    for i in range(-10,11):
        turn = rotation(pi/2+i*BAY)
        for role,m in lane(i):
            yield role,m.apply_transform(turn)
