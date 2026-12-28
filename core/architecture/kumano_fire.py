"""Imagined Kumano fire procession palace. Metres, Y up; unlit pitch bundles."""
from math import sin, cos, pi
from .kigumi import block, solid
from .garan import place, slope
from .woolhall import cut_stock
from .yoshino import shrine
from .stave import _round_stock as rod


def collet(height):
    """Four mitred hardwood slips bed downwards in a flared square mortise."""
    yield 'shaft',block(-.2,.2,0,height,-.2,.2)
    sleeve = cut_stock([-.8,-.4,.4,.8],[0,1.4],[-.8,-.4,.4,.8],
                       lambda i,j,k: (i,k)!=(1,1))
    for v in sleeve.vertices:
        if v[1]>1:
            for axis in (0,2):
                if abs(v[axis])<.6:
                    v[axis] *= 1.5
    yield 'socket',sleeve
    for i in range(4):
        slip = solid([(s*r,y,r) for s in (-1,1) for y in (0,1.4)
                      for r in (.2,.4+y/7)])
        yield from place([('slip',slip)],0,0,i)


def torch(h):
    yield from collet(h)
    yield 'cup',rod((0,h,0),(0,h+.22,0),.64)
    for i in range(16):
        a = i*pi/8
        top = h+2.4+.35*sin(5*a)
        yield 'pitch' if i%3 else 'resin',rod((.48*cos(a),h+.22,.48*sin(a)),
            (.95*cos(a),top,.95*sin(a)),.093)
    for j in range(3):
        y = h+.45+.54*j
        r = .65+.12*j
        for i in range(16):
            yield 'hoop',rod((r*cos(i*pi/8),y,r*sin(i*pi/8)),
                             (r*cos((i+1)*pi/8),y,r*sin((i+1)*pi/8)),.067)


def terrace(level):
    foot = -4*level-3
    for x in range(5,21,5):
        for z in (1,7):
            yield 'ishi',block(x-.8,x+.8,foot-.5,foot,z-.8,z+.8)
            yield 'pile',block(x-.36,x+.36,foot,-1,z-.36,z+.36)
        yield 'bearer',block(x-.34,x+.34,-1,-.48,0,8)
        for j in range(level):
            y = foot+4*j
            yield 'nuki',block(x-.15,x+.15,y+.2,y+.56,.4,7.6)
            yield 'brace',rod((x,y+.56,1),(x,y+3.9,7),.15)
    for i in range(9):
        z = .12+i*.97
        yield 'joist',block(4,22,-.48,-.18,z-.12,z+.12)
    for i in range(32):
        yield 'board',block(4,22,-.18,0,i/4,(i+1)/4)
    for i in range(5):
        x = 6+3.5*i
        yield from place(torch(4+.75*i),x,2)
    for z in (.12,7.88):
        for i in range(72):
            x = 4.125+i/4
            yield 'picket',block(x-.05,x+.05,0,1,z-.06,z+.06)
        yield 'rail',block(4,22,1,1.16,z-.1,z+.1)


def raised(stock,x,y,z):
    for role,m in stock:
        yield role,m.apply_translation([x,y,z])


def members():
    yield 'earth',block(-61,61,-5,-3.5,-2,74)
    for j in range(7):
        for side in (-1,1):
            for role,m in raised(terrace(j),0,4*j,8*j):
                if side<0:
                    m.apply_scale([-1,1,1])
                yield role,m
        for i in range(24):
            z = 8*j+i/3
            yield 'tread',block(-4,4,z/2,z/2+1/6,z,z+1/3)
        for x in (-3,0,3):
            yield slope('stringer',x-.26,x+.26,8*j,8*j+8,lambda x,z:z/2-.55,.55)
            yield 'pile',block(x-.24,x+.24,-3.5,4*j+1.33,8*j+3.76,8*j+4.24)
    for x,y,z in ((0,28,56),(-39,16,32),(39,16,32)):
        yield 'ishi',block(x-17,x+17,-3.5,y-1.3,z,z+14)
        yield from raised(shrine(),x,y,z)
