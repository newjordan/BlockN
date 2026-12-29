"""Tokushima Ai — speculative river exchange for indigo, metres Y up."""
from math import pi, sin, cos
from trimesh.creation import annulus
from .bonsho import rod
from .woolhall import block, cut_stock


def frame():
    """Installed shape: pin bows down 12 mm through the offset tenon bore."""
    x = [-.8,-.4,-.1,.1,.4,.8]
    y = [11,11.4,11.6,12]
    z = [-.65,-.3,0,.3,.65]
    def bow(m):
        a,b,c = m.vertices.T
        b[(abs(b-11.5)<.11)&(c==0)] -= .012
        return m
    yield 'bearing',cut_stock(x,y+[12.6,13.4,14],z,lambda i,j,k: not (
        j<3 and 1<=i<=3 and k in (1,2) or i==2 and j==1 or 1<=i<=3 and j==4))
    yield 'tenon',bow(cut_stock(x,[1,*y],z,lambda i,j,k: j==0 or
        (1<=i<=3 and k in (1,2) and not (j==2 and i==2))))
    yield 'pin',bow(cut_stock(x[2:4],y[1:3],[-.9,-.3,0,.3,.9],lambda *_: True))


def hoist():
    for z in (-2,2):
        for role,m in frame():
            yield role,m.apply_translation([0,0,z])
        for s in (-1,1):
            yield 'brace',rod((.65*s,8,z),(4*s,1,z),.23)
    yield 'shaft',rod((0,13,-5.6),(0,13,3),.38)
    yield 'drum',annulus(.38,.75,2,sections=32).apply_translation([0,13,0])
    for z in (-5,-3.3):
        yield 'rim',annulus(4.7,5,.22,sections=48).apply_translation([0,13,z])
        for i in range(12):
            a = i*pi/6
            yield 'spoke',rod((.36*cos(a),13+.36*sin(a),z),(4.74*cos(a),13+4.74*sin(a),z),.12)
    for i in range(48):
        a = i*pi/24
        yield 'tread',rod((4.85*cos(a),13+4.85*sin(a),-5),(4.85*cos(a),13+4.85*sin(a),-3.3),.13)
    yield 'rope',rod((.75,4,0),(.75,13,0),.044)
    yield 'bale',block(-.25,1.75,1.3,2.8,-.83,.83)
    for s in (-1,1):
        for z in (-.7,.7):
            yield 'sling',rod((.75+s,2.8,z),(.75,4,0),.05)
        yield 'gold',block(.66+s*.6,.84+s*.6,1.29,2.81,-.84,.84)


def machines():
    for x in (-16,16):
        for role,m in hoist():
            yield role,m.apply_translation([x,0,0])


def roof(x,y,z,w,d):
    yield 'ridge',block(x-.23,x+.23,y+4,y+4.53,z-d,z+d)
    for side in (-1,1):
        for i in range(20):
            for j in range(4*d):
                tile = block(i/20,(i+1)/20,0,.16,j*.5-d,j*.5+.5-d)
                u,v,t = tile.vertices.T
                v += y+4*(1-u)**1.45+.64*(t/d)**8*u
                u *= w
                if side<0:
                    tile.apply_scale([-1,1,1])
                yield 'kawara',tile.apply_translation([x,0,z])
        for a in range(-d+1,d,2):
            for k in range(5):
                def p(i):
                    return x+side*w*i/5,y+4*(1-i/5)**1.45-.15,z+a
                yield 'rafter',rod(p(k),p(k+1),.16)


def members():
    yield 'water',block(-49,49,-3,0,-28,43)
    yield 'quay',block(-42,42,-2,1,-9,39)
    for x in (-32,-16,0,16,32):
        for level in range(3):
            y = 1+level*6
            for i in range(32):
                a = x-8+i*.5
                yield 'board',block(a,a+.5,y,y+.3,6,36)
            for z in range(7,36,4):
                yield 'beam',block(x-8,x+8,y+5.45,y+6,z-.27,z+.27)
                for a in (x-7,x+7):
                    yield 'post',block(a-.31,a+.31,y+.3,y+5,z-.31,z+.31)
                    yield 'gold',block(a-.7,a+.7,y+5,y+5.45,z-.5,z+.5)
                    if z<35:
                        for k in range(12):
                            b = z+.44+.28*k
                            yield 'screen',block(a-.09,a+.09,y+.3,y+5.45,b,b+.11)
                if z<35:
                    for s in (-1,1):
                        for j in range(3):
                            a = x+s*(2.5+j*1.42)
                            yield 'vat',rod((a,y+.3,z+2),(a,y+1.71,z+2),.67)
                            yield 'bale',rod((a,y+1.71,z+2),(a,y+1.74,z+2),.58)
            for i in range(12):
                a = x-6+i
                yield 'bale',block(a,a+.94,y+3,y+5.45,6.8,7)
                yield 'paper',block(a+.34,a+.6,y+4,y+4.55,6.78,6.8)
        yield from roof(x,19,21,8,18)
        for z in (7,35):
            for i in range(-13,14):
                a = x+i*.5
                yield 'plaster',block(a-.25,a+.25,19,19+4*(1-abs(i)/16)**1.45,z-.12,z+.12)
    for x in (-16,16):
        for a in (x-6,x+6):
            for z in (-7,4):
                yield 'red',block(a-.4,a+.4,1,19.4,z-.4,z+.4)
            yield 'beam',block(a-.42,a+.42,19.4,20,-8,5)
        for z in (-7,4):
            yield 'beam',block(x-6,x+6,18.8,19.4,z-.3,z+.3)
        yield from roof(x,19.7,-1,8,7)
    yield from machines()
