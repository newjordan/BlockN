"""Qasr al-Fidda: the silver road crosses the gorge through an assay octagon."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .waraq import X, origin, RISE, IRON, JADE, OCHRE, inlet, sector_mesh
from .mizan import GOLD, BLUE

SILVER = (194, 216, 233, 255)
ROAD = 1.36


def widths(i):
    return 22 if 3 <= i <= 4 else 10 if i in (1,6) else 6


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(X+x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def piece(tag,index,mesh,color):
        m.mesh('finial',mesh,part=tag,fidda=index)
        m.placements[-1].material = color

    lay('entry',7,-RISE,5.5,24,RISE,5)
    inlet(m,z,f,lambda t,x,*args: lay(t,x-X,*args),'fidda.feed')
    for i in range(8):
        lay('step',17,-RISE,8.2+.4*i,4,RISE+.17*(i+1),.4,OCHRE)
    lay('works',9,-RISE,17.6,20,RISE+ROAD,12.8)
    lay('bearing_bank',-1.5,-RISE,17,1,RISE+ROAD,3)
    lay('head',0,-RISE,10.1,1.4,RISE+5.4,2.2)
    lay('head',0,ROAD,13.05,1.4,4.04,3.7)
    lay('flume',0,5.4,11.95,.8,.16,5.9,JADE)
    for s in (-1,1):
        lay('lip',s*.54,5.4,11.95,.28,.54,5.9,OCHRE)
    lay('fall',0,3.46,14.93,.8,2.1,.06,JADE)

    def local(tag,x,y,v,w,h,d,color=None):
        lay('galena' if tag=='pulp' else tag,x-X,y+ROAD,v-11,w,h,d,BLUE if tag=='pulp' else color)
    waraq.stamp_hall(m,local,piece,f+ROAD,z-11,'fidda')
    lay('tail',0,ROAD,21.55,.8,.16,4.9,JADE)
    # Riffles flank the open central stream; successive aprons spill onto lower beds.
    for i in range(6):
        v,y = 27+6*i, .8-i
        lay('terrace',0,-RISE,v,5,RISE+y-.16,6)
        lay('wash',0,y-.16,v,4,.16,6,JADE)
        lay('spill',0,y,v-2.96,.8,1 if i else .72,.08,JADE)
        for s in (-1,1):
            lay('rim',s*2.25,y-.16,v,.5,.8,6,OCHRE)
            for k in range(9):
                lay('riffle',s*1.25,y,v-2.5+.6*k,1.5,.25,.14,IRON)
                for n in range(4):
                    lay('ore',s*(.7+.36*n),y,v-2.72+.6*k,.24,.12+.05*((n+k)%3),.24,SILVER)

    # Transverse arch barrels fan out beneath the weigh house and gate towers.
    for i in range(8):
        v = 24+8*i
        w = max(widths(i-1),widths(i))
        if i:
            lay('pier',14,-RISE,v,w,RISE-3.64,1.5)
            lay('spine',14,-3.64,v,w,3.85,.3)
        w = widths(i)
        for j in range(w):
            m.ring('gallery_arch','z',z+v+4,X+14.5-w/2+j,3.25,f-3.64,.6,
                   f'fidda.span.{i}.{j}',0,1,'convoy')
        lay('road',14,.21,v+4,w,1.15,8)
        for s in (-1,1):
            x = 14+s*(w/2-.3)
            lay('guard',x,ROAD,v+4,.6,.9,8)
            for k in range(4):
                lay('tooth',x,ROAD+.9,v+1+2*k,.6,.75,1)
        if i in (1,6):
            for s in (-1,1):
                x = 14+3*s
                lay('tower',x,ROAD,v+4,2.8,11,5)
                for k in range(3):
                    lay('band',x,ROAD+3+3*k,v+4,3,.35,5.2,BLUE)
                    for side in (-1,1):
                        lay('merlon',x+side,ROAD+11,v+2+2*k,.8,1,1)
            for k in range(5):
                m.ring('gallery_arch','x',X+14,z+v+2+k,1.6,f+ROAD+4,.5,
                       f'fidda.gate.{i}.{k}',.45,1,'convoy')
            lay('murder_walk',14,ROAD+6.55,v+4,3.2,1,5)
    lay('abutment',14,-RISE,91,12,RISE+ROAD,6)
    octagon(m,lay,piece,f+ROAD,z)
    balances(lay)


def octagon(m,lay,piece,f,z,prefix="fidda"):
    """Star canopy centred at X+14, z+56; lay uses the road datum."""
    cx,cz = X+14,z+56
    half = 7.5*tan(tau/16)
    for i in range(8):
        start = len(m.placements)
        lay('respond',14+half,ROAD,48.5,1.1,12,1.1)
        for k in range(2):
            y = 2.4+6*k
            lay('abacus',14+half,ROAD+y-.4,48.5,1.12,.4,1.12,GOLD)
            m.ring('gallery_arch','x',cx,cz-7.5,half-.55,f+y,.5,f'{prefix}.arc.{i}.{k}',.5,1.1,'assay')
            lay('frieze',14,ROAD+y+3.5,48.5,2*half,.5,1,BLUE)
        m.turn_by(start,tau*i/8,cx,cz)
        # Each chord skips one vertex, leaving the central octagon open.
        start = len(m.placements)
        m.ring('gallery_arch','x',cx,cz-5.5,5.35,f+12.4,.5,f'{prefix}.rib.{i}',0,.6,'star')
        m.turn_by(start,tau*(i+.5)/8,cx,cz)
    for j in range(96):
        u = tau*j/96
        piece('belt',j,sector_mesh(cx,cz,6.8,8.7,u,u+tau/96,f+12.4,f+13),GOLD)
        for k in range(24):
            a,b = k*.06,(k+1)*.06
            r,R = 7.65*cos(a),7.65*cos(b)
            t = u+(k%2)*tau/192
            piece('shell',(j,k),sector_mesh(cx,cz,r,r+.6,t,t+tau/96,f+13+8*sin(a),f+13+8*sin(b),R,R+.6),
                  SILVER if (j+2*k)%12<3 else BLUE)


def balances(lay):
    for s in (-1,1):
        for v in (53,56,59):
            x = 14+s*3.8
            lay('bench',x,ROAD,v,2.4,.86,1.6,IRON)
            lay('scale',x,ROAD+.86,v,.1,1.6,.1,GOLD)
            lay('beam',x,ROAD+2.4,v,1.8,.1,.1,GOLD)
            for side in (-1,1):
                a = x+side*.84
                lay('chain',a,ROAD+1.3,v,.04,1.1,.04,GOLD)
                lay('pan',a,ROAD+1.22,v,.66,.08,.66,GOLD)
                for k in range(3):
                    lay('ingot',a,ROAD+1.3,v+.2*(k-1),.5,.12,.16,SILVER if side==1 else BLUE)


def intact(members):
    c = Counter()
    crowns = {}
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            key = t['opening_id']
            c[key] += 1
            crowns[key] = p.position
        if 'fidda' in t:
            c[t['part'],t['fidda']] += 1
    for i in range(8):
        for j in range(widths(i)):
            key = f'fidda.span.{i}.{j}'
            if c[key]!=1 or abs(crowns[key][0]-(X+14.5-widths(i)/2+j))>1e-5:
                return False
    keys = ['fidda.feed']+[f'fidda.line.{v}.{i}' for v in (24,32) for i in range(1,5)]
    keys += [f'fidda.roof.{i}' for i in range(32)]+[f'fidda.gate.{i}.{k}' for i in (1,6) for k in range(5)]
    keys += [f'fidda.rib.{i}' for i in range(8)]+[f'fidda.arc.{i}.{k}' for i in range(8) for k in range(2)]
    return (all(c[key]==1 for key in keys) and all(c['spindle',i]==1 for i in range(4)) and
            all(c['float',i]==1 and c['felloe',i]==2 and c['arm',i]==2*(i%3==0) for i in range(24)) and
            all(c[tag,i]==1 for tag in ('cam','shoe','tappet','pestle') for i in range(12)) and
            all(c['belt',j]==1 and all(c['shell',(j,k)]==1 for k in range(24)) for j in range(96)))


def lanes():
    yield -4,-3,0,0,6,2.1
    yield -4,17,0,5.4,6.6,2.1
    yield 16,17,0,6,8,2.1
    for i in range(8):
        yield 16,17,.17*(i+1),8+.4*i,8.4+.4*i,2.1
    yield 16,17,ROAD,11.2,23,2.1
    yield 3,17,ROAD,14.5,15.5,2.1
    yield 13,17,ROAD,22,23,2.1
    yield 13,15,ROAD,22,93,3.5
    yield 11,17,ROAD,54,55,2.1
    yield -.36,.36,5.56,1.95,14.9,.2
    yield -.36,.36,1.52,19.1,24,.2
    for i in range(6):
        yield -.36,.36,.8-i,24.08+6*i,30+6*i,.2


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
