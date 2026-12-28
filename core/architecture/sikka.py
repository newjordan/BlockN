"""Sikka: water-powered mint and three treasury aisles under a Cordoban star."""
from collections import Counter
from math import sin, cos, tau
import numpy as np
from .albolafia import RISE, JADE, OCHRE
from .dyeworks import inlet, X
from .grammar import Bounds, paved_below
from .historic import hull, sector_mesh
from .watercourt import origin

GOLD = (249, 191, 63, 255)
IRON = (68, 46, 48, 255)


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def piece(tag,index,mesh,color):
        m.mesh('finial',mesh,part=tag,mint_index=index)
        m.placements[-1].material = color

    lay('threshold',X-3,-.4,4,4,.4,2)
    lay('court',X+17,-.4,12,44,.4,14)
    for a,b in [(-5,12),(15,39)]:
        lay('court',X+(a+b)/2,-.4,29,b-a,.4,20)
    lay('court',X+13.5,-.4,37,3,.4,4)
    for x in (-4,0,4,8,11,38):
        lay('footing',X+x,-6.48,22,1,6.08,34)
    for x in (20,25,30,35):
        lay('footing',X+x,-6.48,10,1,6.08,10)
    for x in (-4.5,38.5):
        lay('rampart',X+x,0,23,1,5,32)
        for j in range(16):
            lay('merlon',X+x,5,8+2*j,1,1,1)
    for v in (5.5,38.5):
        x,w = (20,38) if v<6 else (17,42)
        lay('rampart',X+x,0,v,w,5,1)
        for j in range(w//2):
            lay('merlon',X+x-w/2+1+2*j,5,v,1,1,1)
    inlet(m,z,f,lay,'sikka.feed')
    lay('chute',X,5.4,10,.8,.16,2,JADE)
    for s in (-1,1):
        lay('lip',X+s*.5,5.4,10,.2,.5,2,OCHRE)

    # Overshot wheel; shaft lobes depress the short ends of pivoted helves.
    def radial(tag,j,x,a,r,R,w,t,color):
        piece(tag,j,hull([(X+x+dx,f+2.6+u*cos(a)-b*sin(a),z+11.5+u*sin(a)+b*cos(a))
                          for dx in (-w/2,w/2) for u in (r,R) for b in (-t,t)]),color)

    for i in range(32):
        a = tau*i/32
        radial('bucket',i,0,a,2,2.48,1.6,.06,JADE)
        for s in (-1,1):
            radial('rim',i,s*.65,a,1.94,2.14,.2,.21,IRON)
            if not i%4:
                radial('spoke',i,s*.65,a,.1,2,.18,.1,OCHRE)
    profile = [(.2*cos(i*tau/24),f+2.6+.2*sin(i*tau/24)) for i in range(24)]
    for i in range(5):
        piece('camshaft',i,m.plate(profile,4,'z',z+11.5,X+.5+4*i),IRON)
    for x in (-1.2,2,18):
        lay('bearing',X+x,0,11.5,.5,2.4,1,OCHRE)
    for i in range(10):
        x,a = 3.25+i*1.5,tau*i/10
        radial('lobe',i,x,a,.14,.88,.38,.08,GOLD)
        lay('pivot',X+x,0,14,.54,2,.55,IRON)
        lay('anvil',X+x,0,16,.96,1.2,.96,IRON)
        lay('flan',X+x,1.2,16,.45,.1,.45,GOLD)
        slope = max(0,-.88*cos(a)-.3)/2 if sin(a)>0 else 0
        for tag,l,r,b,t,w,color in [('helve',-2.15,2.3,2,2.3,.34,OCHRE),
                                     ('die',1.7,2.3,1.3,2,.6,GOLD)]:
            piece(tag,i,hull([(X+x+dx,f+y+slope*u,z+14+u) for dx in (-w/2,w/2)
                              for y in (b,t) for u in (l,r)]),color)

    # Thirty 200 mm drops. The west abutment opens only at the bottom landing.
    lay('treasury',X+25,-6.48,26,26,.48,22)
    for i in range(29):
        lay('tread',X+13.5,-6,19.2+.4*i,3,5.8-.2*i,.4)
    lay("abutment",X+15.5,-6,22.5,1,5.6,15)
    for v in (15.5,22.5,29.5,36.5):
        for i in range(5):
            lay('vault_pier',X+16.5+5*i,-6,v,1,2.1,1)
            if i:
                m.ring('gallery_arch','x',X+14+5*i,z+v,2,f-3.9,.5,f'sikka.cross.{v}.{i}',0,1,'vault')
        lay('haunch',X+26.5,-1.4,v,21,1,1)
    for v in (19,26,33):
        for i in range(42):
            m.ring('gallery_arch','z',z+v,X+16.25+.5*i,3,f-3.9,.5,f'sikka.cell.{v}.{i}',0,.5,'vault')
        for x in (19,24,29,34):
            for s in (-1,1):
                lay('strongbox',X+x,-6,v+s*2,2,.8,1,IRON)
                for k in range(4):
                    lay('ingot',X+x-.72+.48*k,-5.2,v+s*2,.38,.22,.76,GOLD)

    # Two superposed horseshoe orders carry the drum. Eight offset chord
    # arches leave the centre clear rather than meeting in a single boss.
    cx,cz = X+27,z+26
    for j in range(16):
        start = len(m.placements)
        for level in range(2):
            y = 5*level
            if level:
                lay("stilt",cx+1.95,y-2.4,16.2,.68,2.4,.9,OCHRE)
            lay('assay_pier',cx+1.95,y,16.2,.88,2.3,1)
            lay('capital',cx+1.95,y+2.3,16.2,1.08,.3,1.1,GOLD)
            m.ring('gallery_arch','x',cx,cz-9.8,1.55,f+y+2.6,.4,f'sikka.order.{j}.{level}',.45,1,'assay')
        m.turn_by(start,tau*j/16,cx,cz)
    for i in range(8):
        start = len(m.placements)
        m.ring('gallery_arch','x',cx,cz-3.75,8.6,f+10,.46,f'sikka.star.{i}',0,.4,'rib')
        m.turn_by(start,tau*i/8,cx,cz)
    for j in range(96):
        piece("cornice",j,sector_mesh(cx,cz,9.25,10.6,j*tau/96,(j+1)*tau/96,f+9.88,f+10),GOLD)
    for k in range(32):
        a,b = k*.047,(k+1)*.047
        for j in range(96):
            t = (j+.5*(k%2))*tau/96
            mesh = sector_mesh(cx,cz,9.96*cos(a),10.56*cos(a)+.6*sin(a),t,t+tau/96,
                               f+10+10.56*sin(a),f+10+10.56*sin(b),9.96*cos(b),10.56*cos(b)+.6*sin(b))
            piece('cupola',(k,j),mesh,GOLD if j%12 in (k%12,(-k)%12) else JADE)


def intact(members):
    keys,parts = Counter(),Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            keys[t.get('opening_id')] += 1
        if 'mint_index' in t:
            parts[t['part'],t['mint_index']] += 1
    required = ['sikka.feed']+[f'sikka.star.{i}' for i in range(8)]
    required += [f'sikka.order.{i}.{j}' for i in range(16) for j in range(2)]
    required += [f'sikka.cell.{v}.{i}' for v in (19,26,33) for i in range(42)]
    required += [f'sikka.cross.{v}.{i}' for v in (15.5,22.5,29.5,36.5) for i in range(1,5)]
    return (all(keys[key]==1 for key in required) and
            all(parts['cornice',j]==1 for j in range(96)) and
            all(parts['cupola',(k,j)]==1 for k in range(32) for j in range(96)) and
            all(parts['camshaft',i]==1 for i in range(5)) and
            all(parts['bucket',i]==1 and parts['rim',i]==2 and parts['spoke',i]==2*(i%4==0) for i in range(32)) and
            all(parts[tag,i]==1 for tag in ('lobe','helve','die') for i in range(10)))


def lanes():
    yield -.38,.38,5.56,1.95,9,.2
    yield -.38,.38,5.56,9,11,.2
    for l,r,a,b in [(-3.7,-2.7,3,18.5),(-3,24,6.4,7.6),(-3,19.8,17,18),
                    (19,23.6,14,15),(19,19.8,14,18),(23,23.6,7,26),(23,31,25,27),(13,14,17,19)]:
        yield l,r,0,a,b,2.1
    for i in range(30):
        yield 13,14,-.2*(i+1),19.02+.4*i,19.38+.4*i,2.1
    yield 13,14,-6,31,33.5,2.1
    yield 13,36,-6,32.5,33.5,2.1
    yield 20.15,20.95,-6,19,33,2.1
    for v in (19,26):
        yield 17,36,-6,v-.5,v+.5,2.1

def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,m.y_f,origin(m)]
    for a,b,y,c,d,h in lanes():
        lane = Bounds((a,y,c),(b,y+h,d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
