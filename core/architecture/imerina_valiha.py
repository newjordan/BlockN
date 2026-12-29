"""Imagined Malagasy highland music court. Metres, Y up; not a reconstruction."""
from math import pi, cos, sin
from .bothnia_risti import turn
from .garan import slope
from .hakama_shoro import rod
from .kigumi import block
from .woolhall import cut_stock


def fork(p=.075):
    """Two rhombic drifts traverse both leaves and the intervening diamond spacer.

    Cut in coordinates parallel to the two pitches. Level the lower ends
    on the tie, leaving the upper ends proud as crossed horns.
    """
    if not .05 <= p <= .1:
        raise ValueError('drift half-width')
    grid = [-.48,-.2-p,-.2+p,.2-p,.2+p,.48]
    def form(m):
        u,v = m.vertices[:,:2].copy().T
        u[u==-9] = -8-v[u==-9]
        v[v==-9] = -8-u[v==-9]
        m.vertices[:,0] = u-v
        m.vertices[:,1] = 22+1.5*(u+v)
        return m
    for i,role in enumerate(('rosewood','ochre','vermilion')):
        a = [-9,*grid,3.25] if i==0 else grid
        b = [-9,*grid,3.25] if i==2 else grid
        def keep(j,k,l):
            return (j-(i==0),k-(i==2)) not in ((1,1),(3,3))
        yield role,form(cut_stock(a,b,[-.54+.36*i,-.18+.36*i],keep))
    for d in (-.2,.2):
        yield 'drift',form(block(d-p,d+p,d-p,d+p,-.83,.83))


def valiha(h):
    """Overscale tube zither sculpture with sixteen strings on two bridge rings."""
    yield 'bamboo',rod((0,0,0),(0,h,0),.53)
    for y in (.3,h-.3):
        yield 'rosewood',rod((0,y-.1,0),(0,y+.1,0),.64)
    for j in range(16):
        x,z = .65*cos(j*pi/8),.65*sin(j*pi/8)
        yield 'gold',rod((x,.3,z),(x,h-.3,z),.022)


def hall():
    for j in range(80):
        yield 'board',block(-9,9,-.35,0,-17+j*.425,-16.58+j*.425)
    for z in range(-16,17,4):
        yield 'tie',block(-9,9,9.4,10,z-.3,z+.3)
        for s in (-1,1):
            x = s*8
            yield 'ishi',block(x-.65,x+.65,0,.55,z-.65,z+.65)
            yield 'rosewood',block(x-.39,x+.39,.55,9.4,z-.39,z+.39)
            for y in (.6,8.7,9.15):
                yield 'gold',block(x-.43,x+.43,y,y+.14,z-.43,z+.43)
            seat = block(min(7.5*s,7.99*s),max(7.5*s,7.99*s),10,11,z-.18,z+.18)
            top = seat.vertices[:,1]>10
            seat.vertices[top,1] = 22-1.5*abs(seat.vertices[top,0])
            yield "seat",seat
            yield slope('rafter',min(0,x),max(0,x),z-.18,z+.18,lambda a,b:22-1.5*abs(a),.55)
        if abs(z)==16:
            for x in (-8,8):
                yield "corbel",block(x-.38,x+.38,9.0,9.4,min(z*1.026875,z*1.08),max(z*1.026875,z*1.08))
            for role,m in fork():
                yield role,m.apply_translation([0,0,z*1.055])
            yield 'tie',block(-9,9,9.4,10,z*1.055-(.58 if z>0 else .54),z*1.055+(.58 if z<0 else .54))
            for j in range(-19,20):
                x = j*.4
                yield 'ochre' if j%3 else 'ivory',block(x-.19,x+.19,10,21.65-1.5*abs(x),z-.09,z+.09)
    yield 'ridge',block(-.32,.32,21.55,22,-16.34,16.34)
    for s in (-1,1):
        for i in range(32):
            x = i*.26
            for j in range(96):
                z = -16.32+.34*j
                role = 'straw' if (i+j*7)%5 else 'honey'
                if (i+min(j%12,12-j))%16 in (6,7):
                    role = 'rust'
                yield slope(role,min(s*x,s*(x+.259)),max(s*x,s*(x+.259)),z,z+.337,
                            lambda a,b:22.55-1.5*abs(a),.16)
        for j in range(8):
            z = -14+j*4
            yield from turn(valiha(5+3*sin((j+.5)*pi/8)),0,6*s,z)
            for k in range(12):
                a = z-1.55+k*.26
                yield 'vermilion',block(s*8-.075,s*8+.075,0,2.4+abs(k-5.5)*.6,a,a+.24)
        for j in range(14):
            z = -13+j*2
            yield 'tie',block(min(s,4*s),max(s,4*s),.48,.63,z-.24,z+.24)
            for x in (1.3*s,3.7*s):
                yield 'rosewood',block(x-.12,x+.12,0,.48,z-.17,z+.17)


def members():
    yield 'earth',block(-49,49,-1,-.35,-49,49)
    for j in range(4):
        angle = j*pi/2
        yield from turn(hall(),angle,-31*sin(angle),-31*cos(angle))
    for j in range(5):
        yield 'rust',rod((0,-.35+j*.3,0),(0,-.05+j*.3,0),10-j*.55)
    for j in range(24):
        angle = j*pi/12
        for role,m in valiha(9+4*cos(4*angle)):
            yield role,m.apply_translation([6*sin(angle),1.15,6*cos(angle)])
