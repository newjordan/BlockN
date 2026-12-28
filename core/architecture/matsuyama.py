"""Nobori-ishigaki ridge approach. Two stair curtains rise east to the keep."""
from core.architectural_geometry import extrude_profile
from . import jokamachi, masugata, tenshukaku
from .garan import place
from .kigumi import block


def lift(stock, x, y, z=0, turn=0):
    for role, mesh in place(stock, x, z, turn):
        mesh.vertices[:, 1] += y
        yield role, mesh


def elbow():
    """Rebated knees clasp a transverse butterfly driven from the parapet walk."""
    left = [(0,3.9),(-.14,3.83),(-.14,4.13),(0,4.06)]
    right = [(-x,y) for x,y in reversed(left)]
    yield 'downhill', extrude_profile([(-.2,3.4),(0,3.4),*left,(0,4.36),(-.2,4.36)], .4)
    yield 'uphill', extrude_profile([(0,3.4),(.2,3.4),(.2,4.8),(0,4.8),*right], .4)
    yield 'butterfly', extrude_profile(left+right[1:-1], .54)
    yield 'riser', block(-.2,.2,0,3.4,-.16,.16)
    yield 'flashing', block(-.2,0,4.36,4.45,-.55,.55)
    yield 'flashing', block(0,.2,4.8,4.9,-.55,.55)


def terrace(length, y):
    # Individual battered revetment courses stand outside a compacted core.
    yield 'earth', block(0,length,-4,y,-8,8)
    for s in (-1,1):
        rows = round((4+y)/.6)
        for j in range(rows):
            a = -4+(4+y)*j/rows
            b = -4+(4+y)*(j+1)/rows
            for i in range(length//2):
                m = block(i*2,i*2+2,a,b,min(8*s,9*s),max(8*s,9*s))
                v = m.vertices
                outer = v[:,2]*s>8.5
                v[outer,2] += s*.006*(y-v[outer,1])**2
                yield 'ishi', m


def flight(base):
    for i in range(8):
        x, y = i*4, base+i*1.2
        yield from lift(terrace(4,y),x,0)
        for j in range(6):
            a = x+1.6+j*.4
            yield 'tread', block(a,a+.4,y,y+.2*(j+1),-2.5,2.5)
        for z in (-8,8):
            start = .2 if i else 0
            yield from lift(masugata.loopholes(3.8-start),x+start,y,z)
            yield from lift(elbow(),x+4,y,z)
            # Close the vertical gap between the two tile slopes.
            yield 'plaster', block(x+3.8,x+4,y+4.45,y+4.8,z-.12,z+.12)
            for s in (-1,1):
                yield 'string', block(x,x+4,y,y+.15,z+s*.44-.1,z+s*.44+.1)


def members():
    for k in range(3):
        x,y = 44*k,9.6*k
        yield from lift(terrace(12,y),x-6,0)
        yield from lift(jokamachi.yaguramon(),x,y,turn=1)
        for s in (-1,1):
            yield from lift(masugata.loopholes(4.26),x,y,3.42 if s>0 else -7.68,1)
            start = x-6+(.2 if k else 0)
            yield from lift(masugata.loopholes(x+6-start),start,y,s*8)
        if k<2:
            yield from lift(flight(y),x+6,0)
    yield 'summit', block(94,134,-4,19.2,-18,18)
    yield from lift(tenshukaku.members(),116,19.2,turn=3)
