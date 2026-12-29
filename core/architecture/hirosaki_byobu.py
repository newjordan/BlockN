"""Hirosaki Byōbu — imagined snow lantern honmaru. Metres, Y up.
Four folding screen galleries. Prescribed concertina motion, not a load model.
"""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .mino import sleeve
from .tenshukaku import members as keep
from .woolhall import cut_stock


BAYS = range(-22,19,5)
L = 2.15


def upright(m,x,y):
    m.vertices[:] = m.vertices[:,[2,0,1]]
    return m.apply_translation([x,y,0])


def stock(d=.032):
    """Mortised shoe and square pintle pierced together for a transverse key."""
    y = [0,.25-d,.25+d,.5]
    a = [-.075,-d,d,.075]
    yield 'shoe',cut_stock([-.36,*a,.36],y,[-.34,-.075,.075,.34],
        lambda i,j,k: not (k==1 and 0<i<4 or i==2 and j==1))
    yield 'pintle',cut_stock(a,y+[4.8],[-.075,.075],lambda i,j,k: i!=1 or j!=1)
    yield 'lockpin',block(-d,d,.25-d,.25+d,-.46,.46)
    yield 'bronze',upright(sleeve(4.3,.075,.115,True),0,2.65)


def panel(second):
    yield 'fold' if second else 'root',block(.31,.42,.54,4.74,-.06,.06)
    yield 'stile',block(L-.42,L-.31,.54,4.74,-.06,.06)
    for y in (.54,1.82,3.34,4.6):
        yield 'rail',block(.42,L-.42,y,y+.14,-.06,.06)
    for lo,hi in ((.68,1.82),(1.96,3.34),(3.48,4.6)):
        for i in range(10):
            x = .42+i*.131
            yield 'paper' if lo==1.96 else 'cedar',block(x,x+.13,lo,hi,-.022,.022)
        for i in range(1,10,2):
            x = .42+i*.131
            yield 'lattice',block(x-.02,x+.02,lo,hi,.022,.049)
    if not second:
        yield 'knuckle',upright(trimesh.creation.cylinder(radius=.053,height=4.28,sections=48),L,2.64)
    for y in (.7,2.6,4.44):
        if not second:
            yield 'socket',upright(sleeve(.4,.118,.18,False,True),0,y)
            yield 'strap',block(.18,.31,y-.08,y+.08,-.04,.04)
        h = y+(.1 if second else -.1)
        yield 'eye',upright(sleeve(.19,.055 if second else .053,.085,False,True),0 if second else L,h)
        a,b = (.085,.31) if second else (L-.31,L-.085)
        yield 'strap',block(a,b,h-.06,h+.06,-.03,.03)


def pivots():
    for k in range(4):
        tangent = np.array([(1,0,0),(0,0,1),(-1,0,0),(0,0,-1)][k])
        for x in BAYS:
            yield k,x*tangent+30*np.cross(tangent,[0,1,0]),L*tangent


def moving():
    for k,p,offset in pivots():
        for second,q in enumerate((p,p+offset)):
            yield from place(panel(second),q[0],q[2],k)


def gallery():
    for x in BAYS:
        yield from place(stock(),x,30)
        yield 'stop',block(x+4.36,x+4.64,0,4.8,29.86,30.14)
    for x in range(-23,23,5):
        yield from place(wedged_bent(1.5,0,0,4.8),x,32.5,1)
        yield "outrigger",block(x-.14,x+.14,4.52,4.8,29.7,30.8)
        for s in (-1,1):
            yield from tokyo(x,5.16,32+s*2,s)
    for z in (30,31,34):
        yield 'keta',block(-23.3,22.3,4.8,5.16,z-.21,z+.21)
    yield from place(sori(24.6,3.7,3.68,2.6,5.9),-.5,32)
    yield 'ridge',block(-21.6,20.6,8.5,8.86,31.82,32.18)
    for i in range(180):
        x = -23+i*.25
        yield 'board',block(x,x+.249,-.18,0,29.5,34.5)


def lantern(h):
    yield 'ice',block(-.4,.4,0,.25,-.4,.4)
    yield 'snow',block(-.23,.23,.25,h,-.23,.23)
    yield 'flame',block(-.34,.34,h,h+.6,-.34,.34)
    for a in (-.34,.34):
        for b in (-.34,.34):
            yield 'ice',block(a-.04,a+.04,h,h+.6,b-.04,b+.04)
    for j,r in enumerate((.57,.45,.32,.17)):
        yield 'snow',block(-r,r,h+.6+j*.15,h+.75+j*.15,-r,r)


def members():
    yield 'snow',block(-41,41,-.5,-.18,-41,41)
    yield from keep()
    for k in range(4):
        yield from place(gallery(),0,0,k)
        for r in (20,23,26,38):
            for i in range(-10,11):
                if abs(i)<2:
                    continue
                t = i*np.pi/44
                a = t+k*np.pi/2
                radius = r if r<38 else r/np.cos(t)
                for role,m in place(lantern(1+.7*np.cos(8*t)),radius*np.sin(a),radius*np.cos(a)):
                    yield role,m.apply_translation([0,-.18,0])
    yield from moving()
