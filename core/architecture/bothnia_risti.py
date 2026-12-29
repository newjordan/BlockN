"""Risti — speculative Bothnian double-cross log church, metres, Y up."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock
from .hakama_shoro import rod


def turn(stream,angle,x=0,z=0):
    matrix = rotation_matrix(angle,[0,1,0])
    matrix[:3,3] = [x,0,z]
    for role,m in stream:
        yield role,m.apply_transform(matrix)


def log(upper,opening=False,p=.07):
    """Housed ends, full projecting horns and vertical square drift holes."""
    if not .04<=p<=.1:
        raise ValueError('drift radius')
    xs = [-6.66,-6.24,-6-p,-6+p,-5.76,-1.5,1.5,5.76,6-p,6+p,6.24,6.66]
    def keep(i,j,k):
        if i in (1,2,3,7,8,9):
            return j==upper and not (i in (2,8) and k==1)
        return True
    for a,b in ([(0,5),(6,11)] if opening else [(0,11)]):
        yield 'fir' if upper else 'pine',cut_stock(xs[a:b+1],[0,.2,.4],[-.24,-p,p,.24],
                                                 lambda i,j,k:keep(i+a,j,k))


def facade(index,door):
    x,z = [(0,30),(-6,24),(-12,18),(-18,12),(-24,6)][index]
    angle = pi/2 if index%2 else 0
    for row in range(30):
        gap = row<12 if door else 9<=row<24
        for role,m in turn(log(index%2,gap),angle,x,z):
            yield role,m.apply_translation([0,.4*row,0])
    for y in range(0,12,2):
        yield from turn([('drift',block(5.93,6.07,y,y+2,-.07,.07) if index%2 else block(-6.07,-5.93,y,y+2,-.07,.07))],angle,x,z)
    def trim():
        base,head = (0,4.8) if door else (3.6,9.6)
        for s in (-1,1):
            yield 'ivory',block(1.4*s-.1,1.4*s+.1,base,head,-.33,.33)
        yield 'ivory',block(-1.8,1.8,head,head+.22,-.39,.39)
        if not door:
            for j in range(5):
                for k in range(10):
                    yield 'glass',block(-1.3+j*.52,-.78+j*.52,base+k*.6,base+.6+k*.6,-.04,.04)
                yield 'ivory',block(-1.33+j*.52,-1.27+j*.52,base,head,-.11,.11)
            for k in range(10):
                yield 'ivory',block(-1.3,1.3,base+k*.6,base+.07+k*.6,-.12,.12)
    yield from turn(trim(),angle,x,z)


def slope(r,R,y,Y,w,W,rows,n):
    # Ruled courses taper towards the ridge; each shingle has a raised butt.
    for j in range(rows):
        for i in range(n):
            m = block(i,i+1,0,.12,0,1)
            for v in m.vertices:
                t = (j+v[2])/rows
                v[:] = (2*v[0]/n-1)*(w+(W-w)*t),y+(Y-y)*t+v[1]-.07*v[2],R+(r-R)*t
            m.invert()  # increasing course coordinate points inward (-Z)
            yield ('tar','slate','tar','blue')[(i+abs(j%10-5))%4],m


def arm():
    for s in (-1,1):
        yield from turn(slope(0,6.65,11.75,20,12.45,12.45,24,66),s*pi/2,0,18.45)
        for j in range(25):
            z = 6+j
            yield 'rafter',rod((6.4*s,11.72,z),(0,19.66,z),.17)
            if j%4==0:
                yield 'brace',rod((s*5.8,12.2,z),(0,16,z),.18)
    for z in range(6,31,4):
        yield 'tie',block(-6.2,6.2,12,12.4,z-.19,z+.19)
        yield 'king',block(-.2,.2,12.4,19.7,z-.2,z+.2)
    for j in range(20):
        a = 6.25-.31*j
        yield 'pine',block(-a,a,12+j*.39,12.39+j*.39,29.76,30.24)
    yield 'ridge',block(-.15,.15,19.96,20.33,6,31)
    for j in range(15):
        z = 9+j*1.25
        for x in (-3,3):
            yield 'board',block(x-2,x+2,.57,.7,z-.31,z+.31)
            yield 'fir',block(x-2,x+2,.7,1.49,z+.19,z+.31)
            for a in (-1.8,0,1.8):
                yield 'pew',block(x+a-.11,x+a+.11,0,.57,z-.3,z+.3)


def tower_face():
    yield 'mast',block(-6.35,-5.65,0,20,-6.35,-5.65)
    for j in range(19):
        for side in (-1,1):
            m = block(5.89-.3*j,6,12.4+j*.4,12.8+j*.4,5.7,5.94)
            yield 'fir',m.apply_scale([side,1,1])
    yield 'plate',block(-6.35,6.35,20,20.6,5.65,6.35)
    for i in range(-6,7):
        yield 'rib',rod((i,20.46,6.85),(i*.66,22.93,4.6),.14)
    yield from slope(4.6,7,20.6,23,7,4.6,9,38)


def lantern():
    a = tan(pi/8)
    yield 'stave',block(-4.6*a-.16,-4.6*a+.16,23,30,4.44,4.76)
    for j in range(16):
        yield 'louvre',block(-4.6*a+.16,4.6*a-.16,23+j*.42,23.23+j*.42,4.4,4.8)
    yield 'gold',block(-4.6*a,4.6*a,29.72,30,4.33,4.87)
    for R,r,y,Y,n in [(5.6,3.35,30,32,8),(3.35,1.9,32,37,15),(1.9,.14,37,46,24)]:
        yield from slope(r,R,y,Y,R*a,r*a,n,14)


def members():
    yield 'snow',block(-35,35,-1.4,-.8,-35,35)
    for x in range(-2,3):
        for z in range(-2,3):
            if x*z and max(abs(x),abs(z))==2:
                continue
            yield 'ishi',block(x*12-6,x*12+6,-.8,-.2,z*12-6,z*12+6)
            for j in range(36):
                u = x*12-6+j/3
                yield 'board',block(u,u+.33,-.2,0,z*12-6,z*12+6)
    for k in range(4):
        for i in range(5):
            yield from turn(facade(i,i==0),k*pi/2)
        for j in range(4):
            yield from turn([('tread',block(-2,2,-.8,-.2*j,30+j*.5,30.5+j*.5))],k*pi/2)
            yield from turn(slope(.08,6,12,18,6,.08,20,32),j*pi/2,12*(-1)**(k//2),12*(-1)**(k%2))
        for a in range(-5,6):
            for s in (-1,1):
                yield from turn([('hip',rod((12+a,12,12+s*6),(12,17.85,12),.12)),
                                 ('hip',rod((12+s*6,12,12+a),(12,17.85,12),.12))],k*pi/2)
        yield from turn(arm(),k*pi/2)
        yield from turn(tower_face(),k*pi/2)
    for j in range(8):
        yield from turn(lantern(),j*pi/4)
    yield 'gold',block(-.14,.14,46,50,-.14,.14)
    yield 'gold',block(-1.23,1.23,48.4,48.64,-.14,.14)
