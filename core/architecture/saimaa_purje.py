"""Purje: five floating pine auditoria off Savonlinna. Concept, metres, Y up."""
from math import sin, pi
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


SIDES = (-1,1)


def partners():
    """Fore and aft jaws close around square spar; both C cramps slide down from above."""
    for turn in (0,2):
        jaw = cut_stock([-1,-.65,-.5,-.4,.4,.5,.65,1],[0,.72],[0,.4,.68,.9],
                        lambda i,j,k: not (i==3 and k==0 or i in (1,5) and k==2))
        hook = cut_stock([.5,.65,1,1.24],[0,.72],[-1.15,-.9,-.68,.68,.9,1.15],
                         lambda i,j,k: i==2 or k in (0,4) or i==0 and k in (1,3))
        yield from place([('jaw',jaw),('hook',hook)],0,0,turn)


def sail(level):
    # Anticlastic surface: high clews at opposite corners, scalloped side hems.
    def height(x,z):
        u,v = x/12,z/28
        return 10+level*5+v*v*9+6*u*v+(1-u*u)*(7+3*level)
    for z in range(-28,29,4):
        for s in SIDES:
            x = 12*s
            h = height(x,z)
            yield 'mast',block(x-.4,x+.4,0,h+2,z-.4,z+.4)
            for y in (0,h-1):
                for r,m in partners():
                    yield r,m.apply_translation([x,y,z])
            yield 'cap',block(x-.5,x+.5,h+2,h+2.45,z-.5,z+.5)
            yield 'stay',rod((x,h+2,z),(x*.65,height(x*.65,z),z),.105)
            yield 'knee',rod((x,h-5,z),(x*.66,height(x*.66,z),z),.23)
            if z<28:
                yield 'hem',rod((x,h,z),(x,height(x,z+4),z+4),.31)
                for d in (0,4):
                    yield 'brace',rod((x,1,z+d),(x,height(x,z+4-d)-.7,z+4-d),.13)
        for x in range(-12,12):
            yield 'rib',rod((x,height(x,z),z),(x+1,height(x+1,z),z),.28)
    for i in range(56):
        z = i-28
        for j in range(52):
            x = j*.5-13
            m = block(x,x+.5,.28,.46,z,z+1)
            for p in m.vertices:
                p[1] += height(p[0],p[2])
            yield 'copper' if j in (0,51) or i in (0,55) else ('linen' if j%8 else 'pine'),m
            if j%4==2:
                yield 'lath',rod((x,height(x,z),z),(x,height(x,z+1),z+1),.13)


def theatre(level):
    for x in range(-12,13,3):
        yield 'pontoon',block(x-1.2,x+1.2,-2.8,-.9,-31,31)
    for z in range(-30,31):
        yield 'floorbeam',block(-14,14,-.9,-.24,z-.27,z+.27)
    for i in range(124):
        yield 'board',block(-14,14,-.24,0,i*.5-31,i*.5-30.5)
    for i in range(31):
        z = -24+i*1.1
        h = (31-i)*.21
        yield 'riser',block(-10,10,0,h,z,z+1.1)
        for j in range(-14,15):
            if j in (-8,0,8):
                continue
            x = j*.65
            yield 'seat',block(x-.29,x+.29,h,h+.42,z+.2,z+.78)
            yield 'velvet',block(x-.29,x+.29,h+.42,h+.94,z+.2,z+.31)
    yield 'stage',block(-11,11,0,1.3,12,27)
    for j in range(-40,41):
        x = j*.25
        h = 8+level*3+5*sin(j*pi/20)**2
        yield 'pipe',rod((x,1.3,25),(x,h,25),.116)
        y = 7+level*2+2*sin(j*pi/20)**2
        yield 'velvet',block(x-.125,x+.125,y,12+level*2,14,14.36)
        yield 'gold',block(x-.125,x+.125,y-.25,y,14,14.36)
    for s in SIDES:
        yield 'proscenium',block(s*10-.42,s*10+.42,1.3,12+level*2,13.7,14.65)
    yield "gold",block(-10.5,10.5,12+level*2,12.35+level*2,13.7,14.65)
    yield from sail(level)


def members():
    yield 'lake',block(-96,96,-3,-1.9,-62,62)
    for i in range(-2,3):
        yield from place(theatre(2-abs(i)),32*i,abs(i)*9-9)
        if i<2:
            z = max(abs(i),abs(i+1))*9-9
            for d in (-24,15):
                yield 'bridge',block(32*i+14,32*i+18,-.62,0,z+d-2,z+d+2)
