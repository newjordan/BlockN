"""Rukham: cascade gang saws and the marble bourse."""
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
        m.mesh('finial',mesh,part=tag,saw_id=index)
        m.placements[-1].material = color

    lay('threshold',X-3,-.4,4,4,.4,2)
    lay('forecourt',X+5,-.4,7,20,.4,4)
    inlet(m,z,f,lay,'rukham.feed')
    for i in range(3):
        v,y = 11+12*i,-3.2*i
        for l,r in [(-5,10),(13,15),(10,13)]:
            d = 6 if l==10 and i<2 else 12
            lay('terrace',X+(l+r)/2,y-.08,v-2+d/2,r-l,.08,d)
            for j in range(r-l):
                if i<2 and j%3==0:
                    lay('subwall',X+l+j+.5,-6.48,v-2+d/2,1,6.4+y,d)
        if i<2:
            for j in range(16):
                lay('rise',X+11.5,y-3.28,v+4.1875+.375*j,3,3.08-.2*j,.375)
            lay('retaining',X+2.5,y-3.2,v+9.5,15,3.12,1)
        for x in (-4.5,14.5):
            if x>0 and i==2:
                continue
            lay('curtain',X+x,y,v+4,1,4,12)
            for j in range(6):
                lay('tooth',X+x,y+4,v-1+2*j,1,1,1)
        # Each tailrace becomes the next perched headrace.
        start = 9 if not i else v-10.4
        end = v-.45
        invert = 5.56 if not i else y+3.2
        lay('race',X,invert-.16,(start+end)/2,.8,.16,end-start,JADE)
        for side in (-1,1):
            lay('lip',X+.5*side,invert-.16,(start+end)/2,.2,.48,end-start,OCHRE)
        if i:
            lay('nose',X,y,v-2.4,1.2,3.04,.8)
        def rotor(tag,j,x,a,r,R,w,t,color):
            piece(tag,(i,j),hull([(X+x+dx,f+y+1.55+u*cos(a)-b*sin(a),z+v+u*sin(a)+b*cos(a))
                                  for dx in (-w/2,w/2) for u in (r,R) for b in (-t,t)]),color)
        for j in range(24):
            a = tau*j/24
            rotor('float',j,0,a,1.14,1.46,1.6,.055,JADE)
            for side in (-1,1):
                rotor('felloe',j,side*.68,a,1.1,1.26,.18,.17,IRON)
                if not j%3:
                    rotor('spoke',j,side*.68,a,.08,1.14,.16,.07,OCHRE)
        profile = [(.15*cos(j*tau/20),f+y+1.55+.15*sin(j*tau/20)) for j in range(20)]
        piece('saw_axle',i,m.plate(profile,4.8,'z',z+v,X+1),IRON)
        for x in (-1.15,2.6):
            lay('bearing',X+x,y,v,.45,1.4,.8,OCHRE)
        # Slider-crank closure: constant 3 m pitman at three distinct phases.
        a = i*tau/3
        rotor('crank',0,3.32,a,0,.58,.16,.11,GOLD)
        dy,dz = .48*cos(a),.48*sin(a)
        slide = dz+(9-dy*dy)**.5
        piece('pitman',i,hull([(X+x,f+y+1.55+h+delta,z+v+t) for x in (3.4,3.58)
                                for h in (-.09,.09) for delta,t in [(dy,dz),(0,slide)]]),OCHRE)
        lay('block',X+5.5,y,v+5.5,3,1.24,2.8,(245,236,213,255))
        for j in range(2):
            lay('guide',X+3.5+4*j,y,v+5.5,.3,1.35,7,IRON)
            lay('runner',X+3.5+4*j,y+1.35,v+slide+2.5,.3,.4,5,OCHRE)
            lay('yoke',X+5.5,y+1.35,v+slide+5*j,4,.4,.24,GOLD)
        for j in range(7):
            piece('blade',(i,j),hull([(X+4.3+.4*j+x,f+y+h,z+v+slide+t)
                                      for x in (-.03,.03) for h in (1.24,1.57) for t in (0,5)]),IRON)

    lay('exchange',X+28,-6.48,36,26,.08,26)
    for x in (15.5,40.5):
        for v in (24,48):
            lay('bastion',X+x,-6.48,v,3,12.48,3)
            for j in range(4):
                lay('crest',X+x+(-1)**j,6,v+(-1)**(j//2),.9,1,.9)
    for side in (-1,1):
        lay('wall',X+28,-6.4,36+12.5*side,22,5,1)
        for j in range(11):
            lay('crest',X+18+2*j,-1.4,36+12.5*side,1,1,1)
        for j in range(7):
            lay('sample',X+19+3*j,-6.4,36+9*side,2,1.3,2,JADE if j%2 else OCHRE)
    lay('wall',X+40.5,-6.4,36,1,5,21)
    # Two concentric double orders; staggered open diamonds admit light.
    cx,cz = X+28,z+36
    for n,r in [(12,7.46),(16,10.05)]:
        for j in range(n):
            start = len(m.placements)
            for k in range(2):
                b = -6.4+5*k
                lay('shaft',cx+2,b,36-r,.82,5 if not k else 4.95,.9)
                lay('abacus',cx+2,b+2.3,36-r,1.1,.3,1.1,GOLD)
                m.ring('gallery_arch','x',cx,cz-r,1.55,f+b+2.6,.4,f'rukham.{n}.{j}.{k}',.45,.94,'bourse')
            m.turn_by(start,tau*j/n,cx,cz)
        for j in range(96):
            piece('bond',(n,j),sector_mesh(cx,cz,r-.55,r+.85,j*tau/96,(j+1)*tau/96,f+3.55,f+3.9),GOLD)
    for k in range(30):
        a,b = k*.05,(k+1)*.05
        for j in range(96):
            if light(k,j):
                continue
            t = (j+.5*(k%2))*tau/96
            mesh = sector_mesh(cx,cz,7.3*cos(a),7.98*cos(a)+.5*sin(a),t,t+tau/96,
                               f+3.9+8*sin(a),f+3.9+8*sin(b),7.3*cos(b),7.98*cos(b)+.5*sin(b))
            piece('shell',(k,j),mesh,GOLD if j%8 in (k%8,-k%8) else JADE)


def light(k,j):
    return k<23 and abs(k%8-4)+abs(j%8-4)<3


def intact(members):
    count = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            count[t.get('opening_id')] += 1
        if 'saw_id' in t:
            count[t['part'],t['saw_id']] += 1
    for i in range(3):
        if count['saw_axle',i]!=1 or count['pitman',i]!=1 or count['crank',(i,0)]!=1:
            return False
        if any(count['blade',(i,j)]!=1 for j in range(7)):
            return False
        for j in range(24):
            if count['float',(i,j)]!=1 or count['felloe',(i,j)]!=2 or count['spoke',(i,j)]!=2*(j%3==0):
                return False
    return (count['rukham.feed']==1 and
            all(count[f'rukham.{n}.{j}.{k}']==1 for n in (12,16) for j in range(n) for k in range(2)) and
            all(count['bond',(n,j)]==1 for n in (12,16) for j in range(96)) and
            all(count['shell',(k,j)]==1-light(k,j) for k in range(30) for j in range(96)))


def lanes():
    yield -.38,.38,5.56,1.95,9,.2
    yield -.38,.38,5.56,9,10.55,.2
    yield -3.5,-2.5,0,3,7,2.1
    yield -3,12,0,6,7,2.1
    for i in range(3):
        v,y = 11+12*i,-3.2*i
        if i:
            yield -.38,.38,y+3.2,v-10.4,v-.45,.2
        yield 11,12,y,v-2-(1 if not i else 0),v+4,2.1
        yield 8.4,12,y,v+2,v+3,2.1
        yield 8.4,9.4,y,v,v+8,2.1
        if i<2:
            for j in range(16):
                yield 11,12,y-.2*(j+1),v+4.01+.375*j,v+4.36+.375*j,2.1
    yield 11,38,-6.4,35.5,36.5,2.1
    yield 27.5,28.5,-6.4,28.5,43.5,2.1

def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,m.y_f,origin(m)]
    for a,b,y,c,d,h in lanes():
        lane = Bounds((a,y,c),(b,y+h,d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
