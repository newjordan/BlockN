"""Bisket-inspired festival square. Speculative sal Rath underframes, Y up, m."""
from math import pi, sin, cos
from trimesh.creation import annulus, cylinder
from trimesh.transformations import rotation_matrix
from .garan import place
from .kigumi import block
from .woolhall import cut_stock
from .nyatapola import members as shrine
from .bhaktapur import window
from .hida import timber


def chassis():
    # Paired through mortises on each drawbar; axle shoulders take inward thrust.
    for s in (-1,1):
        yield 'drawbar',cut_stock(sorted([1.6*s,2.2*s]),[.9,1.22,1.78,2.1],
            [-6,-2.28,-1.72,1.72,2.28,3],lambda i,j,k:not(j==1 and k in (1,3)))
    for z in (-2,2):
        shaft = cut_stock([-2.6,-2.38,-2.2,-1.6,1.6,2.2,2.38,2.6],
            [1.1,1.22,1.78,1.9],[-.4,-.28,-.13,.13,.28,.4],
            lambda i,j,k:i==3 or j==1 and 1<=k<=3 and not(i in (1,5) and k==2))
        yield 'axletree',shaft.apply_translation([0,0,z])
        for s in (-1,1):
            yield 'tusk',block(*sorted([2.2*s,2.38*s]),1,2,z-.13,z+.13)


def wheel():
    def roundwood(x,w,r,bore=0):
        m = annulus(bore,r,w,sections=48) if bore else cylinder(r,w,sections=48)
        return m.apply_transform(rotation_matrix(pi/2,[0,1,0])).apply_translation([x,1.5,0])
    yield 'journal',roundwood(2.95,.7,.24)
    yield 'gold',roundwood(3.36,.12,.36)
    yield 'boss',roundwood(2.95,.64,.5,.25)
    yield 'felloe',roundwood(2.95,.48,1.5,1.25)
    for j in range(16):
        a = j*pi/8
        yield 'spoke',timber((2.95,1.5+.46*sin(a),.46*cos(a)),
                             (2.95,1.5+1.29*sin(a),1.29*cos(a)),.085)


def facade(a,h):
    for s in (-1,1):
        x = s*(a-.15)
        yield 'post',block(x-.15,x+.15,h,h+3,a-.3,a)
        for i in range(3):
            yield 'gold',block(x-.19,x+.19,h+.3+i,h+.42+i,a-.34,a+.04)
        yield 'strut',timber((x,h+1,a),(1.35*x,h+3,a+1.1),.1)
    yield 'lintel',block(-a-1.2,a+1.2,h+3,h+3.25,a+1,a+1.2)
    yield 'tie',block(-a,a,h+3,h+3.25,a-.3,a)
    for i in range(32):
        for j in range(-1,7):
            m = block(i+.33,i+.67,0,.16,0,7) if j<0 else block(i,i+1,.16,.23,j,j+1)
            x,y,z = m.vertices.T
            t = z/7
            r = a+1.55-(2.25 if a>1.2 else 2.5)*t
            x[:] = (1-x/16)*r
            y += h+3.25+1.12*(t+.35*t*t)
            z[:] = r
            yield ('rib' if j<0 else 'gold' if j==0 else 'red' if i%8 else 'blue'),m


def rath():
    yield from chassis()
    for z in (-2,2):
        for turn in (0,2):
            yield from place(wheel(),0,z,turn)
    for i in range(30):
        z = -3+i*.2
        yield 'board',block(-2.55,2.55,2.1,2.38,z,z+.198)
    yield 'mast',block(-.18,.18,2.38,19,-.18,.18)
    for j,a in enumerate((2.5,1.8,1.1)):
        h = 2.38+j*5
        if j:
            yield 'deck',block(-a,a,h-.24,h,-a,a)
        for side in range(4):
            yield from place(facade(a,h),0,0,side)
            if j:
                for role,m in place(window(),0,a,side,scale=(a-.3)/1.66):
                    yield role,m.apply_translation([0,h,0])
    for j,w in enumerate((.45,.62,.48,.35,.24,.2)):
        yield 'gold',block(-w,w,17.37+.28*j,17.65+.28*j,-w,w)
    yield 'blue',block(.18,1.9,18.32,19,-.04,.04)


STATIONS = [(0,-14,1),(-13,-10,.86),(13,-10,.86),(-23,2,.8),(23,2,.8),(-25,10,.7),(25,10,.7)]


def members():
    yield 'brick',block(-34,34,-.6,0,-24,71)
    for role,m in place(shrine(),0,43):
        if role!='approach':
            yield role,m
    for x,z,k in STATIONS:
        yield from place(rath(),x,z,scale=k)
