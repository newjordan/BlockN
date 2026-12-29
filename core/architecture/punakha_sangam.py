"""Imagined Bhutanese three-bank bazam and hexagonal river shrine. Metres Y up."""
from math import pi, sqrt
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock
from .dzong import rabsel
from .garan import slope


def crib(draft=.12):
    """Headed vertical clamp; drive the tusk along Z above the eighth leaf."""
    if not .05 <= draft <= .2:
        raise ValueError('tusk draft')
    xs = [-.48,-.21,-.1,.1,.21,.48]
    zs = [49.7,50.3]
    for i in range(8):
        y = (i-8)*.8
        yield ('pine','amber')[i%2],cut_stock(xs,[y,y+.8],[42-2*i,*zs,58],
            lambda a,b,c: c!=1 or a in (0,4))
    for role,m in [('clamp',cut_stock(xs,[-6.8,-6.4,0,.32,.65],[49.42,*zs,50.58],
                      lambda a,b,c: not b or (c==1 and 0<a<4 and (a,b)!=(2,2)))),
                   ('tusk',cut_stock(xs[2:4],[0,.32],[49.1,*zs,50.9],lambda *p: True))]:
        _,y,z = m.vertices.T
        q = y==.32
        y[q] += draft*(z[q]-50)
        yield role,m


def arm():
    yield 'ishi',block(-9,9,-16,-6.8,44,64)
    for a,b in [(44,49.42),(50.58,58)]:
        yield 'bed',block(-5,5,-6.8,-6.4,a,b)
    for x in range(-4,5):
        for role,m in crib():
            yield role,m.apply_translation([x,0,0])
        yield 'span',block(x-.41,x+.41,0,.8,11,30)
        yield 'runner',block(x-.41,x+.41,0,.8,30,45)
        for z in (45,51):
            for j in range(4):
                yield 'ballast',block(x-.47,x+.47,0,1.38,z+j,z+j+.98)
    yield 'bed',block(-5,5,-6.8,1.38,58,64)
    yield 'bed',block(-5,5,0,1.38,55,58)
    for i in range(52):
        z = 12+i
        if z<45:
            yield 'joist',block(-5,5,.8,1.38,z+.31,z+.69)
        for j in range(4):
            yield 'board',block(-5,5,1.38,1.6,z+j/4,z+(j+1)/4)
    for i in range(14):
        z = 12+4*i
        for s in (-1,1):
            x = s*4
            yield 'post',block(x-.2,x+.2,1.6,6,z-.2,z+.2)
            for j in range(4):
                a = .4+j*.25
                yield ('gold','jade','red','gold')[j],block(x-a,x+a,6+j*.25,6.25+j*.25,z-.27,z+.27)
            if i<13:
                yield 'red',block(x-.14,x+.14,3,3.2,z+.2,z+3.8)
                for j in range(12):
                    u = z+.35+.3*j
                    yield 'jade',block(x-.08,x+.08,1.6,3,u-.07,u+.07)
        yield 'tie',block(-5.6,5.6,7,7.4,z-.17,z+.17)
        for x in range(-4,5):
            yield 'strut',block(x-.11,x+.11,7.4,9.6-.4*abs(x),z-.14,z+.14)
    for x in range(-4,5):
        h = 9.6-.4*abs(x)
        yield 'ridge',block(x-.12,x+.12,h,h+.36,11.8,64.2)
    for i in range(104):
        z = 12+i/2
        for j in range(-16,16):
            yield slope('slate' if (i+j)%5 else 'blue',j*.375,(j+1)*.375,z,z+.5,
                        lambda x,z: 10-.4*abs(x),.16)


def sector(bridge):
    def panel(a,b,y,h,r,taper=0):
        m = block(a,b,y,y+h,0,1)
        x,H,z = m.vertices.T
        z[:] = r+z-taper*(H-y)
        x *= z/sqrt(3)
        return m
    for i in range(12):
        m = block(-1,1,-16,1.6 if i<11 else 0,i,i+1)
        x,_,z = m.vertices.T
        x *= z.clip(.01)/sqrt(3)
        if not i:
            z[z==0] = .01
        yield 'ishi',m
    yield "board",panel(-1,1,.8,.8,11)
    if not bridge:
        yield "bed",panel(-1,1,0,.8,11)
    for x in (-5,5):
        yield 'mast',block(x-.4,x+.4,1.6,12,9.6,10.4)
    for k in range(4):
        r = 10-2*k
        y = 12+8*k
        yield 'red',panel(-1,1,y,1,r-.5)
        for j in range(9):
            yield "tie",panel(j/5-.84,j/5-.76,y,1,r-1.5)
            yield "tie",panel(j/5-.84,j/5-.76,y,1,r-2.5)
        for i in range(12):
            yield 'gold',panel(i/6-1,i/6-.92,y+.22,.48,r+.5)
        for j in range(8):
            for i in range(36):
                yield 'copper' if j else 'gold',panel(i/18-1,(i+1)/18-1,y+1+j*.5,.5,r+3-j*.8,1.6)
        if k<3:
            # Inner ring carries the next lantern through the pitched skirt.
            yield 'plaster',panel(-1,1,y+1,7,r-2.5)
            for x in range(4-r,r-3,4):
                for role,m in rabsel():
                    yield role,m.apply_scale(.78).apply_transform(rotation_matrix(pi,[0,1,0])).apply_translation([x,y+4.88,r-1.5])
        else:
            yield 'gold',panel(-1,1,y+5,3,.01)


def members():
    yield 'river',block(-74,74,-18,-16,-64,75)
    for i in range(6):
        rot = rotation_matrix(i*pi/3,[0,1,0])
        for role,m in sector(i%2==0):
            yield role,m.apply_transform(rot)
        if not i%2:
            for role,m in arm():
                yield role,m.apply_transform(rot)
