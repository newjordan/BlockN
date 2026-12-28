"""Chichibu-inspired votive procession before a three-crown shrine.
Overscale stationary festival floats; invented demountable chassis. Metres, Y up.
"""
from math import cos, sin, tau
import trimesh
from .garan import place
from .kigumi import block, solid
from .nagahama import roof, SIGNS
from .stave import _round_stock as rod
from .woolhall import cut_stock


def carriage(drop=0, locked=True):
    """Raise the chassis off the axle after withdrawing both fore-aft keys.
    Relative travel shown with runners fixed, independent of ground plane.
    """
    if drop < 0 or (locked and drop):
        raise ValueError('withdraw keys first')
    for s in SIGNS:
        x = s*2
        xs = [x+d for d in (-.4,-.2,-.09,.09,.2,.4)]
        z = [-.45,-.25,.25,.45]
        shoe = cut_stock(xs,[1.64,2.2,2.96,3.24,3.46],z,
            lambda i,j,k: not j or (k==1 and 1<=i<=3 and (j!=2 or i!=2)))
        v = shoe.vertices
        edge = v[:,1]==3.24
        v[edge,1] += .12*(.25-v[edge,2])
        yield 'shoe',shoe.apply_translation([0,-drop,0])
        yield 'runner',cut_stock(xs,[2.2,2.96],[-2.5,-.25,.25,2.5],
                                  lambda i,j,k: k!=1 or i in (0,4))
        if locked:
            yield 'draw',solid([(a,y,c) for a in xs[2:4] for top in (False,True)
                                for c in (-.92,.92) for y in [3.24+.12*(.25-c) if top else 2.96]])
        def disc(inner,outer,half):
            return trimesh.creation.annulus(inner,outer,sections=32,
                segment=[(3.1*s+d,1.4-drop,0) for d in (-half,half)])
        yield 'hub',disc(.25,.49,.38)
        yield 'tyre',disc(1.19,1.4,.24)
        for i in range(16):
            a = tau*i/16
            yield 'spoke',rod(*[(3.1*s,1.4-drop+r*cos(a),r*sin(a)) for r in (.47,1.21)],.085)
    yield 'axle',rod((-3.65,1.4-drop,0),(3.65,1.4-drop,0),.24)


def parasol(h,r,cloth):
    for i in range(32):
        a,b = tau*i/32,tau*(i+1)/32
        def point(t,u,dy=0):
            return (r*u*cos(t),h-3*u**.65+dy,r*u*sin(t))
        for j in range(10):
            u,v = .05+.095*j,.145+.095*j
            yield cloth if i%4 else 'gold',solid([point(t,f,d) for t in (a,b)
                                                    for f in (u,v) for d in (0,.09)])
            yield 'rib',rod(point(a,u,-.065),point(a,v,-.065),.07)
        yield 'stay',rod(point(a,.62,-.07),(.23*cos(a),h-5,.23*sin(a)),.056)
        x,y,z = point(a,1)
        for j in range(3+i%2):
            top = y-.85*j
            for role,p,q,w in [('rim',0,.12,.19),('amber' if j%2 else 'rose',.12,.73,.35),
                               ('rim',.73,.85,.19)]:
                yield role,rod((x,top-p,z),(x,top-q,z),w)
    yield 'boss',rod((0,h-.66,0),(0,h+.22,0),.42)


def float_house(h,cloth):
    for s in SIGNS:
        yield from place(carriage(),0,s*2.5)
    for i in range(40):
        z = -5+.25*i
        # Leave service slots above each lock for key withdrawal.
        spans = [(-2.85,-2.24),(-1.76,1.76),(2.24,2.85)] if 1.5<abs(z+.125)<3.5 else [(-2.85,2.85)]
        for a,b in spans:
            yield 'board',block(a,b,2.96,3.18,z,z+.25)
    for s in SIGNS:
        for z in (-4,0,4):
            x = 2*s
            yield 'pillar',block(x-.2,x+.2,3.18,8.3,z-.2,z+.2)
            yield 'masu',block(x-.46,x+.46,8.3,8.8,z-.46,z+.46)
            yield 'tie',block(x-.24,x+.24,8.8,9.2,z-2,z+2)
        for i in range(33):
            z = (i-16)*.28
            yield 'gold',block(s*2.65-.05,s*2.65+.05,3.18,4.24,z-.05,z+.05)
        yield 'rail',block(s*2.65-.12,s*2.65+.12,4.24,4.42,-4.7,4.7)
    for i in range(24):
        z = -4.8+i*.4
        yield 'deck',block(-3,3,9.2,9.46,z,z+.4)
    yield 'mast',rod((0,9.46,0),(0,h+1,0),.25)
    for s in SIGNS:
        for t in SIGNS:
            yield 'brace',rod((2*s,9.46,4*t),(0,h-5,0),.12)
    yield from parasol(h,5.6,cloth)
    yield 'gold',rod((0,h+1,0),(0,h+2,0),.48)


def shrine():
    for i in range(5):
        yield 'ishi',block(-36+i,36-i,.6*i,.6*i+.6,-13+i,13-i)
    for level in range(3):
        y = 3+level*10
        w = 8-level*2
        for i in range(-w,w+1):
            x = 3.8*i
            for z in (-6,0,6):
                yield 'hashira',block(x-.35,x+.35,y,y+7,z-.35,z+.35)
                for j in range(4):
                    d = .48+.3*j
                    yield 'masu' if j%2 else 'gold',block(x-d,x+d,y+7+.45*j,y+7.45+.45*j,z-d,z+d)
            yield 'nuki',block(x-.31,x+.31,y+8.8,y+9.4,-7,7)
        yield 'deck',block(-4*w,4*w,y+9.4,y+10,-7,7)
        if level==2:
            for i in range(-w,w+1):
                x = 3.8*i
                yield 'king',block(x-.24,x+.24,y+10,y+13.72,-.21,.21)
            yield 'purlin',block(-4*w,4*w,y+13.72,y+14,-.16,.16)
            yield from place(roof(11,3.8*w+4,y+9,5,24,128),0,0,1)
        else:
            for side in SIGNS:
                for i in range(-w,w+1):
                    x = 3.8*i
                    yield 'strut',rod((x,y+6,6*side),(x,y+8.2,10*side),.15)
                for role,m in roof(5,3.8*w+4,y+8,2,12,128):
                    if role!='ridge' and side*m.centroid[0]>0:
                        yield from place([(role,m)],0,7*side,1)


def members():
    yield 'ground',block(-39,39,-1,0,-34,35)
    yield from place(shrine(),0,21)
    for i in range(-2,3):
        for j in range(3):
            yield from place(float_house(17+3*j-abs(i),('jade','rose','indigo')[j]),14*i,14*j-26)
