"""Huế Sen — imagined water-puppet court. Waterline Y=1.2 m."""
from math import pi, sin, cos
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def bearing(y,h,width,flare=0):
    m = trimesh.creation.annulus(r_min=.1,r_max=.2,height=h,sections=32)
    for p in m.vertices:
        a,b,v = p
        if a*a+b*b>.02:
            k = (width+flare*(.5-v/h))/max(abs(a),abs(b))
            a,b = a*k,b*k
        p[:] = a,y+h/2+v,-b
    return m


def control(travel,angle,flare=.12):
    """Open-ended female track, sliding flared shoe and swivel tiller."""
    if abs(travel)>1.5 or abs(angle)>.08:
        raise ValueError('outside puppet lane')
    track = cut_stock([-.6,-.3,.3,.6],[-.48,-.3,0],[-2,2],lambda i,j,k: not j or i!=1)
    for p in track.vertices:
        if abs(p[0])==.3 and p[1]==-.3:
            p[0] *= 1.4
    yield 'track',track
    yield 'shoe',bearing(-.3,.3,.3,flare).apply_translation([0,0,travel])
    pin = trimesh.creation.cylinder(radius=.099,height=.64,sections=32)
    pin.apply_transform(rotation_matrix(-pi/2,[1,0,0]))
    yield 'pin',pin.apply_translation([0,.02,travel])
    yield 'button',rod((0,.34,travel),(0,.42,travel),.16)
    turn = rotation_matrix(angle,[0,1,0])
    for r,m in tiller():
        yield r,m.apply_transform(turn).apply_translation([0,0,travel])


def tiller():
    yield 'eye',bearing(0,.34,.24)
    yield 'handle',block(-.12,.12,.04,.3,-7,-.24)
    yield 'boom',block(-.12,.12,.04,.3,.24,5.12)
    yield 'stem',rod((0,.3,5),(0,1.33,5),.11)
    for j in range(10):
        a = j*pi/5
        yield 'petal',rod((0,1.33,5),(.61*cos(a),1.62,5+.61*sin(a)),.14)
    robe = block(-.4,.4,1.33,2.35,4.72,5.28)
    robe.vertices[:,0] *= 1-.41*_V
    yield 'robe',robe
    for s in (-1,1):
        yield 'gold',rod((s*.21,2.2,5),(s*.59,2.55,5),.095)
        yield 'hand',rod((s*.59,2.55,5),(s*.59,2.77,5),.1)
    yield 'mask',rod((0,2.35,5),(0,2.88,5),.26)
    for s in (-1,1):
        yield 'ink',rod((s*.1,2.65,5.2),(s*.1,2.65,5.27),.036)
    for j in range(7):
        yield 'gold',rod((0,2.88+j*.06,5),(0,2.94+j*.06,5),.49-.07*j)


def point(a,r,y):
    return r*sin(a),y,r*cos(a)


def lotus(y,r,top):
    """Twelve curling tips per ring; neighbouring sectors share boundary curves."""
    inner = .45 if top else r-4.5
    def surface(a,t):
        lobe = (.5+.5*np.cos(12*a))*(1-t)**3
        radius = r+(inner-r)*t+1.5*lobe
        height = y+(7 if top else 3.6)*t**2+2*lobe
        return radius*np.sin(a),height,radius*np.cos(a)
    for i in range(144):
        a = i*pi/72
        for j in range(10):
            x,h,z = surface(a+_U*pi/72,(j+_W)/10)
            yield 'kawara',solid(np.column_stack((x,h+.14*(1-_V),z)))
            if not i%3:
                p,q = [surface(a,t/10) for t in (j,j+1)]
                yield 'taruki',rod((p[0],p[1]-.1,p[2]),(q[0],q[1]-.1,q[2]),.105)
                if not i%12:
                    yield 'gold',rod((p[0],p[1]+.16,p[2]),(q[0],q[1]+.16,q[2]),.11)
        x,h,z = surface(a+_U*pi/72,0)
        yield 'fascia',solid(np.column_stack((x*(1+.012*_W),h-.38+.49*_V,z*(1+.012*_W))))
        if not i%12:
            yield 'lamp',rod((x[0],y+.2,z[0]),(x[0],y+1.64,z[0]),.34)
    for j in range(1,11,3):
        for i in range(144):
            ends = [surface(k*pi/72,j/10) for k in (i,i+1)]
            yield 'purlin',rod(*[(x,h-.31,z) for x,h,z in ends],.12)


def theatre(levels,phase):
    yield 'pool',block(-14,14,1.14,1.2,-12,12)
    for z in (-1.8,0,1.8):
        yield 'sill',block(-10,10,-.87,-.48,z-.18,z+.18)
        for x in range(-10,11,5):
            yield 'pile',block(x-.2,x+.2,-2,-.87,z-.2,z+.2)
    for j in range(-4,5):
        for r,m in control(1.45*sin(j+phase),.07*sin(2*j+phase)):
            yield r,m.apply_translation([2.25*j,0,0])
    for i in range(48):
        z = -11+i*.19
        yield 'board',block(-10,10,1.4,1.6,z,z+.189)
    for x in range(-10,11,2):
        yield 'tie',block(x-.14,x+.14,1,1.4,-11,-1.88)
        for z in (-10,-3):
            yield 'pile',rod((x,-2,z),(x,1,z),.16)
        yield 'pillar',rod((x,1.6,-2),(x,8,-2),.14)
        if x<10:
            for k in range(12):
                u = x+(k+.5)/6
                yield 'reed',rod((u,1.6,-2),(u,7.7,-2),.074)
    yield 'gold',block(-10.3,10.3,7.7,8,-2.2,-1.8)
    for k in range(levels):
        y,r = 10+5*k,14-2*k
        base = y-1.9 if k else -2
        for i in range(24):
            a,b = i*pi/12,(i+1)*pi/12
            yield 'pillar',rod(point(a,r-1.5,base),point(a,r-1.5,y),.24)
            for h in (y-1.4,y-.45):
                yield 'nuki',rod(point(a,r-1.5,h),point(b,r-1.5,h),.21)
            yield 'brace',rod(point(a,r-1.5,y-1.4),point(b,r-1.5,y-.45),.11)
            yield 'beam',rod(point(a,r-1.5,y-.45),point(a,r-4.5,y+3.15),.2)
            if k<levels-1:
                yield 'tie',rod(point(a,r-4.5,y+3.1),point(a,r-3.5,y+3.1),.24)
        yield from lotus(y,r,k==levels-1)
    yield 'gold',rod((0,y+6.8,0),(0,y+10,0),.5)


def members():
    for i in range(-2,3):
        for r,m in theatre(4-abs(i),i):
            yield r,m.apply_translation([32*i,0,-9*abs(i)])
