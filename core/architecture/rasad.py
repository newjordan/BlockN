"""Rasad: a cleft meridian cap over a water-driven celestial sphere."""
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
        m.mesh('finial',mesh,part=tag,sky_id=index)
        m.placements[-1].material = color
        if tag in ("cap", "sphere", "tie"):
            m.placements[-1].substance = {GOLD: "marble", JADE: "glazed-tile",
                                          OCHRE: "sandstone"}.get(color, "fired-clay-brick")

    cx,cz = X+3,z+23
    blue = (31,54,110,255)
    lay('threshold',X-3,-.4,4,4,.4,2)
    lay('approach',X,-.4,5.5,10,.4,1)
    lay('stylobate',cx,-.4,23,34,.4,34)
    for s in (-1,1):
        for v in (7,39):
            x = cx+15.5*s
            lay('watch',x,0,v,3,12,3)
            for j in range(4):
                lay('crown',x+(-1)**j,12,v+(-1)**(j//2),1,1,1)
        lay('curtain',cx+16.5*s,0,23,1,6,29)
        lay('return',cx+10*s,0,6.5,8,6,1)
        for j in range(15):
            lay('tooth',cx+16.5*s,6,9+2*j,1,1,1)
        for j in range(5):
            # Upright brass quadrants, radial graduations and sighting arms.
            x,v = cx+14*s,15+4*j
            lay('desk',x,0,v,1,.95,3,OCHRE)
            lay('plumb',x,.95,v-1,.14,2.2,.14,IRON)
            for k in range(24):
                a,b = k*tau/96,(k+1)*tau/96
                profile = [(r*cos(t),f+.95+r*sin(t)) for r,t in
                           [(1.9,a),(2.1,a),(2.1,b),(1.9,b)]]
                piece('scale',(s,j,k),m.plate(profile,.18,'z',z+v-1,x),GOLD if k%3 else blue)
            a = (j+1)*tau/24
            piece('arm',(s,j),hull([(x+dx,f+.95+r*sin(a)+h,z+v-1+r*cos(a))
                  for dx in (.09,.2) for r in (0,2.16) for h in (-.07,.07)]),JADE)
    lay('curtain',cx,0,39.5,28,6,1)
    for j in range(14):
        lay('tooth',cx-13+2*j,6,39.5,1,1,1)

    inlet(m,z,f,lay,'rasad.feed')
    lay('flume',X,5.24,15,.8,.32,12,JADE)
    for s in (-1,1):
        lay('lip',X+.5*s,5.24,15,.2,.58,12,OCHRE)
    for v in (10,16,20):
        lay('pier',X,0,v,1,5.24,1)
    # Impulse wheel: off-axis jet strikes the western blade tips.
    lay('pivot',cx,0,23,1.2,4,1.2,OCHRE)
    def band(tag,key,r,R,a,b,y,h,color):
        piece(tag,key,sector_mesh(cx,cz,r,R,a,b,f+y,f+y+h),color)
    for i in range(12):
        for j in range(8):
            band('shaft',(i,j),.06,.3,j*tau/8,(j+1)*tau/8,4+.88*i,.88,IRON)
    for j in range(32):
        a = tau*j/32
        band('rim',j,2.35,2.57,a,a+tau/32,4.25,.75,OCHRE)
        band('vane',j,2.5,3.45,a,a+.045,4.26,.72,JADE)
        if not j%4:
            band('spoke',j,.25,2.4,a,a+.13,4.46,.32,GOLD)
    # Latitude bands and meridians on a hollow lapis globe, with raised stars.
    for k in range(24):
        a,b = (k-12)*.122,(k-11)*.122
        for j in range(48):
            t = j*tau/48
            star = (17*j+31*k+j*k)%29==0
            R = 4.13 if star else 4
            mesh = sector_mesh(cx,cz,3.8*cos(a),R*cos(a),t,t+tau/48,
                               f+10.5+4*sin(a),f+10.5+4*sin(b),3.8*cos(b),R*cos(b))
            piece('sphere',(k,j),mesh,GOLD if star else JADE if not j%6 or not k%6 else blue)
    for side in (-1,1):
        for j in range(16):
            band('boss',(side,j),.25,.6,j*tau/16,(j+1)*tau/16,10.32+side*3.96,.36,GOLD)
    for j in range(96):
        mesh = sector_mesh(0,0,3.96,4.55,j*tau/96,(j+1)*tau/96,-.12,.12)
        mesh.apply_transform([[1,0,0,cx],[0,cos(.41),-sin(.41),f+10.5],
                              [0,sin(.41),cos(.41),cz],[0,0,0,1]])
        piece('ecliptic',j,mesh,GOLD if j%8 else OCHRE)

    # Twenty tangent bays; adjacent chord endpoints coincide at the shafts.
    r = 10.1
    half = r*sin(tau/40)/cos(tau/40)
    for j in range(20):
        start = len(m.placements)
        for k in range(2):
            y = 5*k
            lay('column',cx+half,y,23-r,.68,5,.9)
            lay('impost',cx+half,y+2.61,23-r,.98,.32,1.18,GOLD)
            m.ring('gallery_arch','x',cx,cz-r,1.22,f+y+2.93,.4,
                   f'rasad.{j}.{k}',.38,.92,'instrument')
        m.turn_by(start,tau*j/20,cx,cz)
    for j in range(96):
        band('tie',j,9.35,10.9,j*tau/96,(j+1)*tau/96,10,.55,OCHRE)
    # Maintain a constant sight slot rather than a wedge closing at the zenith.
    for k in range(30):
        a,b = k*.049,(k+1)*.049
        for side in (0,1):
            for j in range(40):
                points = []
                for t in (a,b):
                    for radius in (9.5,10.35):
                        R = radius*cos(t)
                        stop = np.arccos(.78/R)
                        for q in (j,j+1):
                            u = side*tau/2+stop*(q/20-1)
                            points.append((cx+R*cos(u),f+10.55+10*sin(t),cz+R*sin(u)))
                piece('cap',(side,k,j),hull(points),GOLD if j in (0,39) else
                      blue if (j+k)%10 and (j-k)%10 else JADE)


def intact(members):
    count = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            count[t.get('opening_id')] += 1
        if 'sky_id' in t:
            count[t['part'],t['sky_id']] += 1
    def full(tag,ids):
        return all(count[tag,i]==1 for i in ids)
    return (count['rasad.feed']==1 and all(count[f'rasad.{j}.{k}']==1 for j in range(20) for k in range(2))
            and full('shaft',np.ndindex(12,8)) and full('cap',np.ndindex(2,30,40))
            and full('sphere',np.ndindex(24,48)) and full('spoke',range(0,32,4))
            and all(full(tag,range(n)) for tag,n in [('tie',96),('ecliptic',96),('vane',32),('rim',32)])
            and full('boss',((s,j) for s in (-1,1) for j in range(16)))
            and full('scale',((s,j,k) for s in (-1,1) for j,k in np.ndindex(5,24)))
            and full('arm',((s,j) for s in (-1,1) for j in range(5))))


def lanes():
    yield -.38,.38,5.56,1.95,21,.2
    yield -3.4,-2.6,0,3,5.6,2.1
    yield -3,3,0,5.1,5.9,2.1
    yield 2.6,3.4,0,5.5,18,2.1
    yield 2.6,3.4,0,28,38,2.1
    for v in (18,28):
        yield -2,8,0,v-.4,v+.4,2.1
    for s in (-1,1):
        x = 3+12.4*s
        yield x-.4,x+.4,0,14,32,2.1
        yield min(x,3+5*s),max(x,3+5*s),0,22.6,23.4,2.1
        yield 2.6+5*s,3.4+5*s,0,18,28,2.1

def faults(m,boxes):
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[X,m.y_f,origin(m)]
    for a,b,y,c,d,h in lanes():
        lane = Bounds((a,y,c),(b,y+h,d))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(box) for box in near):
            yield lane
