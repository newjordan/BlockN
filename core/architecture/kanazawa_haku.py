"""Kanazawa Haku: six folding landscape halls around a pagoda. Y up, metres."""
from math import cos, sin, pi
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from .gojunoto import members as pagoda
from .kigumi import block, wedged_bent, tokyo
from .nagasaki_jaodori import eye
from .woolhall import cut_stock


def socket():
    # Sliding sill block and matching square foot, pierced together for a tapered key.
    xs = [-.62,-.1,.1,.62]
    ys = [0,.32,.55,1]
    zs = [-.74,-.1,.1,.74]
    for role,part in [ ('sill',cut_stock(xs,ys,zs,lambda i,j,k:k!=1 or (i!=1 and j!=1))),
                       ('foot',cut_stock(xs[1:3],ys,zs[1:3],lambda i,j,k:j!=1)),
                       ('key',block(-.91,.91,.32,.55,-.1,.1))]:
        v = part.vertices
        top = v[:,1]==.55
        v[top,1] += .1*v[top,0]
        yield role,part


def upright(m):
    return m.apply_transform(rotation_matrix(-pi/2,[1,0,0]))


def pivot(left,right):
    yield from socket()
    yield 'journal',upright(cylinder(.15,13.5,sections=32)).apply_translation([0,7.75,0])
    yield 'boss',upright(cylinder(.31,.15,sections=32)).apply_translation([0,14.575,0])
    for h in (1,7.25,13.5):
        for j in range(4):
            angle = left if j%2 else right
            if angle is not None:
                y = h+j*.25
                yield ('west' if j%2 else 'east'),upright(eye(-1 if j%2 else 1,-angle,y,y+.25))


def landscape(i):
    for x in (.85,3.89):
        yield 'stile',block(x,x+.26,1,14.5,-.4,.4)
    for y in (1,14.2):
        yield 'lacquer',block(1.11,3.89,y,y+.3,-.25,.25)
    yield 'paper',block(1.11,3.89,1.3,14.2,-.1,.1)
    for j in range(10):
        u = i*10+j
        x = 1.11+j*.278
        for k in range(40):
            y = 1.3+k*.3225
            role = 'leaf' if (j+k)%3 else 'foil'
            if (u-52)**2+(k-28)**2<57:
                role = 'sun'
            if k<21-abs(u-29)*.52+sin(.5*u):
                role = 'snow' if k>16+cos(u) else 'indigo'
            if k<8+3*sin(.21*u)+2*cos(.36*u):
                role = 'pine'
            if k<3:
                role = 'water'
            yield role,block(x,x+.276,y,y+.32,-.125,-.1)


def screen(angle):
    if not 0<=angle<=pi/3:
        raise ValueError('outside concertina range')
    for i in range(9):
        a = (-1)**i*angle
        origin = [(i-4)*5*cos(a),0,(i%2)*5*sin(angle)]
        for role,m in pivot(-a if i else None,a if i<8 else None):
            yield role,m.apply_translation(origin)
        if i<8:
            turn = rotation_matrix(-a,[0,1,0])
            for role,m in landscape(i):
                yield role,m.apply_transform(turn).apply_translation(origin)


def canopy(base,w,d):
    def form(m):
        for p in m.vertices:
            x,z = abs(p[0]),abs(p[2]-3)
            p[1] += base+5*(min(1-x/w,1-z/d))**1.5+2.7*(x/w)**5*(z/d)**3
        return m
    for i in range(-40,40):
        a,b = w*i/40,w*(i+1)/40
        for j in range(-18,18):
            c,e = 3+d*j/18,3+d*(j+1)/18
            yield 'kawara',form(block(a,b,0,.19,c,e))
            if i%4==0:
                yield 'rafter',form(block(a,a+.18,-.34,0,c,e))
        for z in (3-d,3+d-.18):
            yield 'sun',form(block(a,b,-.65,-.34,z,z+.18))
            yield 'foil',form(block(a,b,-.34,0,z,z+.18))


def hall(angle):
    yield from screen(angle)
    for i in range(-88,88):
        x = i*.25
        for z in range(-6,12,3):
            yield 'board',block(x,x+.249,-.25,0,z,z+3)
    for z in range(-4,11,2):
        yield from wedged_bent(21,z,-1,16)
        yield 'joist',block(-20.8,20.8,-.84,-.25,z-.22,z+.22)
        for s in (-1,1):
            x = 21*s
            yield 'ishi',block(x-.72,x+.72,-1.6,-1,z-.72,z+.72)
            yield from tokyo(x,16,z,s)
    for x in range(-20,21,4):
        for z in (-4,10):
            yield 'column',block(x-.23,x+.23,0,17,z-.23,z+.23)
            yield 'lintel',block(x-2,x+2,17,17.45,z-.28,z+.28)
        for z in (-2,8):
            yield 'drum',block(x-.24,x+.24,17.45,23,z-.25,z+.25)
        yield 'beam',block(x-.19,x+.19,23,23.4,-3,9)
        yield 'tie',block(x-.19,x+.19,17.45,17.85,-5,11)
        for base,w in [(17.85,24),(23.4,21)]:
            if abs(x)<=16:
                prop = block(x-.16,x+.16,0,1,2.84,3.16)
                for p in prop.vertices:
                    rise = 5*min(1-abs(p[0])/w,1-abs(p[2]-3)/(10 if w==24 else 8))**1.5
                    p[1] = base+p[1]*(rise-(.34 if x==0 else 0))
                yield "prop",prop
    for i in range(-80,80):
        x = i*.25
        for z in (-2,8):
            yield 'light',block(x,x+.22,19,23,z-.09,z+.09)
    yield from canopy(17.85,24,10)
    yield from canopy(23.4,21,8)


def members():
    yield from pagoda()
    for j in range(6):
        turn = rotation_matrix(j*pi/3,[0,1,0])
        for role,m in hall(.36+j*.12):
            yield role,m.apply_translation([0,0,-54]).apply_transform(turn)
