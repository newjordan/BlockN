"""Hirosaki snow festival fantasy. Helical galleries on split timber rings, Y up."""
from math import pi, cos, sin
import numpy as np
from .kigumi import block, sori, tokyo
from .chichibu import spin
from .woolhall import cut_stock
from .garan import place
from .hida import timber


STEP = pi/48
R = 4.5


def collar():
    """Two C jaws and post pierced together; drive tapered keys from opposite sides."""
    x = [-.5,-.24,-.18,-.06,.06,.18,.24,.64]
    y = [-.32,-.09,.09,.32]
    def shape(m):
        a,b,c = m.vertices.T
        mask = np.isclose(abs(b),.09)&(abs(a)<.2)
        b[mask] *= 1+.52*c[mask]*np.sign(a[mask])
        return m
    def hole(i,j):
        return i in (2,4) and j==1
    yield 'stem',shape(cut_stock(x[1:-1],[-.8,-.09,.09,.8],[-.24,.24],
                                 lambda i,j,k: not hole(i+1,j)))
    for sign in (-1,1):
        m = cut_stock(x,y,[0,.24,.54],lambda i,j,k:
                      not (k==0 and 1<=i<=5 or hole(i,j)))
        if sign<0:
            m.apply_scale([1,1,-1])
        yield 'jaw',shape(m)
        yield 'kusabi',shape(block(sign*.12-.06,sign*.12+.06,-.09,.09,-.71,.71))


def sweep(i,r0,r1,low,high):
    """Common radial seam planes for planks, stringers and rail caps."""
    m = block(r0,r1,low,high,-1,0)
    r,h,z = m.vertices.T.copy()
    a = (i-z)*STEP
    m.vertices[:] = np.column_stack((r*np.cos(a),1.4+h+.05*(i-z),-r*np.sin(a)))
    return m


def spiral(turns):
    for i in range(96*turns):
        yield 'board' if i%4 else 'tread',sweep(i,4.9,7.6,-.14,0)
        for r in (5.08,7.42):
            yield 'stringer',sweep(i,r-.11,r+.11,-.4,-.14)
            for y in (.42,1.05):
                yield 'nuki',sweep(i,r-.06,r+.06,y,y+.09)
            if i%2==0 or i==96*turns-1:
                yield 'rail',sweep(i,r-.055,r+.055,0,1.05)
    end = 1.4+4.8*turns
    for rise in (.42,1.05):
        yield "nuki",block(5.08,7.42,end+rise,end+rise+.09,-.06,.06)
    for j in range(12):
        rot = spin(j*pi/6)
        bottom = 0
        for level in range(turns+(j==0)):
            h = 1.4+.4*j+4.8*level
            center = h-1.04
            if center-.8>bottom:
                yield 'post',block(R-.24,R+.24,bottom,center-.8,-.24,.24).apply_transform(rot)
            for role,m in collar():
                yield role,m.apply_translation([R,center,0]).apply_transform(rot)
            bottom = center+.8
            yield 'arm',block(R+.24,7.65,h-.72,h-.4,-.17,.17).apply_transform(rot)
            foot = [R+.64,center-.18,0] if not level else [R,center-1.9,0]
            yield "knee",timber(foot,[6.9,h-.84,0],.13).apply_transform(rot)
        yield 'post',block(R-.24,R+.24,bottom,1.4+4.8*turns+2.5,-.24,.24).apply_transform(rot)
        yield 'ishi',block(R-.49,R+.49,-.55,.15,-.49,.49).apply_transform(rot)


def tower(turns):
    yield from spiral(turns)
    top = 1.4+4.8*turns
    yield 'shinbashira',block(-.6,.6,0,top+10,-.6,.6)
    for j in range(12):
        rot = spin(j*pi/6)
        for level in range(turns+1):
            h = 1+4.8*level
            yield 'tie',block(.55,R,h,h+.34,-.16,.16).apply_transform(rot)
            yield 'brace',timber([.55,h+.3,0],[R,h+2.32,0],.1).apply_transform(rot)
        yield 'tie',block(.55,7.8,top+2.5,top+2.9,-.2,.2).apply_transform(rot)
    for tier,(w,h) in enumerate([(8,top+3),(5,top+7)]):
        for side in range(4):
            rot = spin(side*pi/2)
            d = 3.1 if tier==0 else 2.9
            for x in (-d,0):
                yield 'pillar',block(x-.16,x+.16,h-4 if tier else 0,h-.64,d-.16,d+.16).apply_transform(rot)
                for role,m in tokyo(x,h-.64,d,1):
                    yield role,m.apply_transform(rot)
            yield 'lintel',block(-d-.35,d+.35,h-.9,h-.65,d-.18,d+.18).apply_transform(rot)
            if tier:
                yield 'plaster',block(-d,d,h-2.3,h-.9,d-.08,d+.08).apply_transform(rot)
                for k in range(-12,13):
                    x = k*.21
                    yield 'renji',block(x-.04,x+.04,h-2.3,h-.9,d+.08,d+.16).apply_transform(rot)
        for n,(role,m) in enumerate(sori(w,w,w-(.55 if tier else 2.8),3,h,10)):
            yield 'snow' if role=='kawara' and n%7 else role,m
    yield 'shachi',block(-.38,.38,top+10,top+11.6,-.38,.38)


def lantern():
    for w,h,t in [(.68,0,.32),(.38,.32,.88),(.59,1.2,.18),(.48,1.38,.8),(.83,2.18,.24),(.21,2.88,.29)]:
        yield 'snow',block(-w,w,h,h+t,-w,w)
    m = block(-.85,.85,2.42,2.88,-.85,.85)
    m.vertices[m.vertices[:,1]>2.6] *= [.3,1,.3]
    yield 'snow',m
    for j in range(4):
        yield 'light',block(-.31,.31,1.48,2.08,.48,.51).apply_transform(spin(j*pi/2))


def members():
    yield 'ice',block(-35,35,-.8,0,-15,26)
    for x,z,t in [(0,0,4),(-22,7,3),(22,7,3)]:
        yield from place(tower(t),x,z)
        for i in range(10):
            yield 'tread',block(x+5,x+7.5,0,.14*(10-i),z+.34*i,z+.34*(i+1))
    for x in range(-32,33,4):
        for z in (-12,20,24):
            yield from place(lantern(),x,z)
    for x in (-11,11):
        for z in range(-8,20,4):
            yield from place(lantern(),x,z)
