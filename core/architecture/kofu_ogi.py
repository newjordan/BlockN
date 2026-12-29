"""Kōfu Ōgi — conjectural hinoki brisé fan theatre. Metres, Y up."""
from math import pi, tan
import trimesh
from .garan import place
from .nagahama import SIGNS, roof
from .naruto_ningyo import gallery
from .hida_shishi import drum
from .woolhall import block, cut_stock

BAYS = range(-40,41,20)
LEAVES = range(-8,9)
STEP = pi/20


def socket(p=.92):
    """Flat land on bearing carries a blind socket; pin driven edgewise."""
    xs = [-.32,-.105,.105,.32]
    ys = [.4,.58,p-.04,p+.04,1.32]
    zs = [-.08,-.055,-.027,.027,.055,.08]
    yield 'socket',cut_stock(xs,ys,zs,lambda i,j,k:not (
        (1<=k<=3 and i==1 and j>0 or k==2 and j==2)))
    yield 'rib',cut_stock(xs[1:3],ys[1:]+[9.4],zs,lambda i,j,k:
                         (j==3 or 1<=k<=3) and not (j==1 and k==2))
    yield 'pin',block(-.39,.39,p-.04,p+.04,-.027,.027)


def leaf(j):
    eye = drum(0,0,0,.52,.16,.25)
    eye.vertices[:,1] = eye.vertices[:,1].clip(max=.4)
    yield 'eye',eye
    yield from socket()
    for i in range(18):
        a = 3.1+.35*i
        motif = (i-9)**2+4*(abs(j)-4)**2<17
        color = 'sun' if motif else ('cream' if j%2 else 'ochre')
        if i in (0,16,17):
            color = 'ink' if i==16 else 'gold'
        panel = block(-1,1,a,a+.35,-.125,-.08)
        panel.vertices[:,0] *= panel.vertices[:,1]*tan(STEP/2)
        yield color,panel


def action():
    for x in BAYS:
        for j in LEAVES:
            frame = trimesh.transformations.rotation_matrix(j*STEP,[0,0,1])
            frame[:3,3] = [x,4,j*.22]
            for r,m in leaf(j):
                yield r,m.apply_transform(frame)


def stage(h):
    yield 'ishi',block(-10,10,-3,1.66,-10,11)
    for i in range(84):
        yield 'board',block(-10,10,1.66,2,i/4-10,i/4-9.75)
    yield 'shaft',drum(0,4,0,.245,5.6)
    for s in SIGNS:
        z = 2.36*s
        yield 'bearing',drum(0,4,z,.63,.58,.25)
        yield 'plinth',block(-.75,.75,2,3.38,z-.37,z+.37)
        yield 'gold',drum(0,4,2.88*s,.4,.16)
        for i in range(34):
            x = s*(.75+.26*i)
            yield 'renji',block(x-.04,x+.04,2,3.1,-9.9,-9.79)
        a,b = sorted((.65*s,9.66*s))
        yield 'red',block(a,b,3.1,3.26,-10,-9.68)
    # Raised rear music loft with three courses of projecting bracket arms.
    for z in (4,10):
        for i in range(-2,3):
            x = i*4.6
            yield 'red',block(x-.34,x+.34,2,h-1,z-.34,z+.34)
            for k in range(3):
                w = .55+.34*k
                y = h-1.9+.3*k
                yield 'gold' if k==1 else 'red',block(x-w,x+w,y,y+.3,z-.39,z+.39)
        yield 'lintel',block(-10,10,h-1,h-.62,z-.31,z+.31)
    for i in range(-2,3):
        x = i*4.6
        yield 'tie',block(x-.26,x+.26,h-.62,h-.28,3,11)
    for i in range(30):
        yield 'board',block(-10,10,6,6.28,4+.2*i,4.2+.2*i)
    for i in range(-19,20):
        x = i*.5
        yield 'ink',block(x-.24,x+.24,2,h-1,10.34,10.49)
        for k in range(int(h)-9):
            y = h-1-k*.78
            yield 'amber' if (k+i)%5 else 'red',block(x-.19,x+.19,y-.62,y,3.32,3.65)
            yield 'ink',block(x-.13,x+.13,y-.78,y-.62,3.38,3.59)
    yield from place(roof(5,10,h,4,18,48),0,7,1)


def members():
    for x in BAYS:
        yield from place(stage(20-abs(x)/5),x,0)
    for i in range(-9,10):
        yield from place(gallery(),5.3*i,12)
    for i in range(-51,51):
        yield 'apron',block(i,i+1,-3,-.3,-26,-10)
    for i in range(10):
        yield 'tread',block(-4,4,-.3,2-.23*i,-10.42-.42*i,-10-.42*i)
    yield from action()
