"""Aljibe: the hanging filters and the striped forest below them."""
from collections import Counter
import numpy as np
from .albolafia import RISE, JADE, OCHRE
from .dyeworks import X, inlet
from .grammar import Bounds, paved_below
from .watercourt import origin

BLUE = (31,63,117,255)
ROWS = range(12,37,4)
FILES = range(-10,11,4)


def beds():
    # Successively lower inverts; the last court discharges through the roof eye.
    for i in range(3):
        v = 14+5*i
        yield 'filter',v,v+3,4.4-1.6*i,3
        for j in range(4):
            yield 'spill',v+3+.5*j,v+3.5+.5*j,4.8-1.6*i-.42*j,.6


def compose(m):
    z,f = origin(m),m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material,p.substance = color,'glazed-tile'

    def bed(tag,l,r,a,b,y,t,color=None):
        lay(tag,X+(l+r)/2,y,(a+b)/2,r-l,t-y,b-a,color)

    bed('causeway',-15,2,3,10.5,-.4,0)
    bed('causeway',-15,-11.5,10.5,12,-.4,0)
    bed('causeway',-11.5,11.5,10.5,11.5,-.4,0)
    bed('causeway',-10.5,10.5,11.5,12,-.4,0)
    for u in range(-15,2,2):
        bed('cliff',u,u+.7,3,12 if u<-12 else 10.5,-6.48,-.4)
    inlet(m,z,f,lay,'aljibe.feed')
    # Second span: stacked horseshoe and round orders on shared responds.
    bed('abutment',-.6,.6,13,14,0,5.4)
    for i,h in enumerate((.35,2.95)):
        m.ring('gallery_arch','z',z+11,X,2,f+h,.35,f'aljibe.high.{i}',.2 if not i else 0,1.2,'feed')
    bed('lintel',-.6,.6,9,13,5.3,5.4)
    bed('conduit',-.4,.4,9,14,5.4,5.56,JADE)
    for s in (-1,1):
        lay('cheek',X+s*.5,5.4,11.5,.2,.5,5,OCHRE)

    bed('tank',-10.5,10.5,11.5,36.5,-6.48,-6,JADE)
    for a,b in [(11.5,24),(28,36.5)]:
        bed('curtain',-11.5,-10.5,a,b,-6.48,0)
    bed('portal',-11.5,-10.5,24,28,-3,0)
    m.ring('gallery_arch','z',z+26,X-11,1.6,f-5,.4,'aljibe.gate',0,1,'gate')
    for a in (24,27.6):
        bed('jamb',-11.5,-10.5,a,a+.4,-6,-5)
    bed('curtain',10.5,11.5,11.5,36.5,-6.48,0)
    for a in (10.5,36.5):
        bed('curtain',-11.5,11.5,a,a+1,-6.48,-.4 if a<12 else 0)
    for j in range(30):
        bed('descent',-14.5,-11.5,12+.4*j,12.4+.4*j,-6.48,-.2*(j+1))
    bed('landing',-14.5,-10.5,24,28,-6.48,-6)
    bed('revetment',-15,-14.5,12,28,-6.48,.8)
    for u in FILES:
        for v in ROWS:
            for tag,h,t,w,color in [('plinth',-6,-5.7,1,BLUE),('shaft',-5.7,-4.8,.64,None),
                                    ('capital',-4.8,-4.55,1,OCHRE),('die',-4.55,-2.65,.72,None),
                                    ('abacus',-2.65,-2.4,1,BLUE),('crown',-2.4,-.4,.8,None)]:
                lay(tag,X+u,h,v,w,t-h,w,color)
            if u>-10:
                m.ring('gallery_arch','x',X+u-2,z+v,1.55,f-4.55,.35,
                       f'aljibe.x.{u}.{v}',.25,.72,'low')
            if v>12:
                m.ring('gallery_arch','z',z+v-2,X+u,1.6,f-2.4,.4,
                       f'aljibe.z.{u}.{v}',0,.8,'high')
    # Stone lintels across the high order; keep a full two-metre drop shaft.
    for a,b in [(12,29),(31,36.5)]:
        bed('terrace',-10.5,10.5,a,b,-.4,0)
    for s in (-1,1):
        lay('terrace',X+s*5.75,-.4,30,9.5,.4,2)
        lay('rampart',X+s*11,0,24,1,1,25,BLUE)
        for v in range(12,37,2):
            lay('tooth',X+s*11,1,v,1,.85,1)
        for v in (14,35):
            x = X+s*13.5
            if s<0 and v==14:
                continue
            lay("bastion",x,-6.48,v,4,10.48,4)
            lay('belt',x,4,v,4.6,.45,4.6,OCHRE)
            for j in (-1,0,1):
                for k in (-1,0,1):
                    if j or k:
                        lay('merlon',x+j*1.8,4.45,v+k*1.8,1,1.2,1)
    for tag,a,b,h,w in beds():
        bed(tag,-w,w,a,b,h-.16,h,JADE)
        if h>.17:
            bed('fill',-w,w,a,b,0,h-.16)
        for s in (-1,1):
            lay('rim',X+s*(w+.2),0,(a+b)/2,.4,h+.8,b-a,BLUE)
            if tag=='filter':
                for v in (a+.2,b-.2):
                    lay('sill',X+s*1.8,h,v,2.4,.8,.4,OCHRE)
                for j in range(7):
                    lay('grille',X+s*(.24+.4*j),h,(a+b)/2,.12,.7,.16,OCHRE)


def intact(members):
    keys = Counter(p.parameters.get('opening_id') for p in members if p.parameters.get('keystone'))
    wanted = ['aljibe.feed','aljibe.high.0','aljibe.high.1','aljibe.gate']
    wanted += [f'aljibe.x.{u}.{v}' for u in FILES[1:] for v in ROWS]
    wanted += [f'aljibe.z.{u}.{v}' for u in FILES for v in ROWS[1:]]
    return all(keys[k]==1 for k in wanted)


def lanes():
    yield -4.5,-3.5,0,3,10,2.1
    yield -13.5,-3.5,0,9,10,2.1
    yield -13.5,-12.5,0,10,12,2.1
    for j in range(30):
        yield -13.5,-12.5,-.2*(j+1),12+.4*j,12.4+.4*j,2.1
    yield -13.5,-12.5,-6,24,26,2.1
    yield -13.5,-8,-6,25.6,26.4,2.1
    for u in range(-8,9,4):
        yield u-.4,u+.4,-6,13,35,2.1
    for v in range(14,35,4):
        yield -9,9,-6,v-.4,v+.4,2.1
    yield -.39,.39,5.56,1.95,14,.16
    for _,a,b,h,w in beds():
        yield -.16,.16,h,a,b,.15
    yield -.5,.5,-6,29,31,6.5


def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    z = origin(m)
    for a,b,y,c,d,h in lanes():
        floor = m.y_f+y
        lane = Bounds((X+a,floor,z+c),(X+b,floor+h,z+d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
