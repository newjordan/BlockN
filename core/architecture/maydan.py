"""Maydan al-Ma: a flood circus at the elbow of the Cordoban aqueduct."""
from collections import Counter
from math import cos, sin, tau
from .albolafia import JADE, OCHRE, RISE
from .dyeworks import X, inlet
from .historic import sector_mesh
from .watercourt import origin
from .waraq import faults as check

A = 1.3
N = 144
GOLD = (242, 179, 68, 255)
IVORY = (242, 219, 178, 255)
RUSSET = (164, 65, 43, 255)


def compose(m):
    f,z = m.y_f+RISE,origin(m)
    cx,cz = X+52,z+10

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def stone(tag,index,mesh,color):
        m.mesh('gallery_arch',mesh,part=tag,arena=index)
        m.placements[-1].material = color
        m.placements[-1].substance = "limestone"

    lay('apron',X+48,-.45,49.75,4,.45,19.5)
    lay('parade',X+56,-.45,10,90,.45,60)
    for j in range(30):
        lay('raft',X+56,-6.48,-19+2*j,90,6.03,.85)
    lay('forecourt',X+3,-.45,21.5,16,.45,37)
    lay('landing',X+50,-.45,60.5,8,.45,2)
    for i in range(18):
        lay('sleeper',X+3,-6.48,4+2*i,16,6.03,.8)
    for i in range(10):
        lay('sleeper',X+48,-6.48,41+2*i,4,6.03,.8)
    lay('sleeper',X+50,-6.48,60.5,8,6.03,1)
    inlet(m,z,f,lay,'maydan.feed')
    lay('head',X,0,9.5,1.2,5.4,1)
    lay('fall',X,5.4,9.5,.8,.16,1,JADE)
    lay('spout',X+.5,5.4,9.8,.52,.16,.4,JADE)
    lay('veil',X+.68,.32,10,.16,5.24,.8,JADE)
    lay('sluice',X+19.8,0,10,38.4,.32,.8,JADE)
    for s in (-1,1):
        lay('lip',X+19.8,0,10+s*.5,38.4,.48,.2,OCHRE)
        lay('slot',X+3,0,10+s*.68,.6,3,.38)
    lay('shutter',X+3,.65,10,.16,2,1.1,RUSSET)
    lay('winch',X+3,3,10,.48,.3,2,GOLD)

    # Compose the whole cavea in polar coordinates, then stretch even the
    # voussoirs about the same axis. Thus all twelve tunnels flare outwards.
    first = len(m.placements)
    for j in range(N):
        a,b = tau*j/N,tau*(j+1)/N
        def wedge(tag,k,r,R,y,Y,color):
            stone(tag,(j,k),sector_mesh(cx,cz,r,R,a,b,f+y,f+Y),color)
        for k in range(5):
            wedge('pool',k,max(.08,2*k),2*k+2,0,.32,JADE)
        if j not in (70,71,72,73):
            wedge('coping',0,10,10.32,0,.55,OCHRE)
        for k in range(14):
            r,y = 13+k,4.5+.45*k
            # Alternating radial stair strips halve each seating rise.
            if j%12 in (5,6):
                wedge('half',k,r,r+.5,y-.45,y-.225,OCHRE)
                wedge('rise',k,r+.5,r+1,y-.45,y,OCHRE)
            else:
                wedge('bench',k,r,r+1,y-.45,y,IVORY if k%4 else RUSSET)
        wedge('patrol',0,27,29,10.35,10.8,IVORY)
        if j not in (35,36,0,143):
            wedge('guard',0,28.55,29,10.8,11.85,OCHRE)
            if j%2:
                wedge('tooth',0,28.55,29,11.85,12.5,IVORY)
    for i in range(12):
        start = len(m.placements)
        for k in range(16):
            r = 13.5+k
            h = r*sin(tau*2/N)
            top = min(10.35,4.05+.45*k)
            crown = 2.1+.32+h+.4
            m.ring('gallery_arch','z',cz,cx+r,h,f+2.1,.4,f'maydan.via.{i}.{k}',.32,1,'arena')
            for q in range(8):
                t = tau*(2+q)/N
                for l in range(4+k//2):
                    dy = top/(4+k//2)
                    stone('haunch',(i,k,q,l),sector_mesh(cx,cz,r-.5,r+.5,t,t+tau/N,
                          f+l*dy,f+(l+1)*dy),IVORY if l%3 else OCHRE)
            # Cap the tunnel, leaving the polychrome arch exposed beneath.
            courses = int((top-crown)/.6)+1
            for q in range(-2,2):
                for l in range(courses):
                    dy = (top-crown)/courses
                    stone('header',(i,k,q,l),sector_mesh(cx,cz,r-.5,r+.5,q*tau/N,(q+1)*tau/N,
                          f+crown+l*dy,f+crown+(l+1)*dy),IVORY)
        m.turn_by(start,tau*i/12,cx,cz)
    for p in m.placements[first:]:
        x,y,v = p.position
        w,h,d = p.dimensions
        p.position = (cx+A*(x-cx),y,v)
        p.dimensions = (A*w,h,d)

    # South stair climbs to the continuous sentry walk and eastern tribunal.
    for i in range(54):
        v = 39+(53-i)*.38+.19
        lay('scala',cx, -6.48,v,3,6.48+.2*(i+1),.38)
        for s in (-1,1):
            lay('cheek',cx+s*1.68,-6.48,v,.36,7.68+.2*i,.38,OCHRE)
    dx = X+94
    for s in (-1,1):
        lay('tribune',dx,-6.48,10+s*3,8.6,8.88,3)
    for j in range(10):
        m.ring('gallery_arch','z',cz,dx-3.87+.86*j,1.5,f+2.4,.45,f'maydan.gate.{j}',.35,.86,'arena')
    lay('tribune',dx,4.7,10,8.6,6.1,9)
    for j in range(12):
        start = len(m.placements)
        lay('judge_pier',dx+1.07,10.8,6,.52,2.8,.6)
        m.ring('gallery_arch','x',dx,cz-4,.82,f+13.6,.28,f'maydan.dais.{j}',.25,.6,'arena')
        lay('band',dx,14.95,6,2.16,.45,.8,GOLD)
        m.turn_by(start,tau*j/12,dx,cz)
    for j in range(72):
        t = j*tau/72
        for k in range(20):
            a,b = k*.075,(k+1)*.075
            r,R = 3.7*cos(a),3.7*cos(b)
            w = .82 if not j%6 else .55
            stone('melon',(j,k),sector_mesh(dx,cz,r,r+w,t,t+tau/72,f+15.4+5*sin(a),
                  f+15.4+5*sin(b),R,R+w),JADE if j%6 else GOLD)
    for i in range(3):
        lay('throne',dx+1,10.8,8.6+1.4*i,1,.6,1,RUSSET)
        lay('back',dx+1.4,11.4,8.6+1.4*i,.2,1.4,1,GOLD)


def intact(members):
    counts = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            counts[t['opening_id']] += 1
        if 'arena' in t:
            counts[t['part']] += 1
    return (all(counts[f'maydan.gate.{j}']==1 for j in range(10)) and counts['maydan.feed']==1 and all(counts[f'maydan.dais.{i}']==1 and
            all(counts[f'maydan.via.{i}.{k}']==1 for k in range(16)) for i in range(12)) and
            all(counts[tag]==n for tag,n in [('melon',1440),('bench',1680),('half',336),
                ('rise',336),('pool',720),('patrol',144),('haunch',12*8*120)]))


def lanes():
    yield -4,-3,0,3,39.5,2.1
    yield -4,49.5,0,39.1,39.8,2.1
    yield 49,49.6,0,38.1,39.7,2.1
    yield 49,52,0,38.1,38.7,2.1
    yield 51.6,52.4,0,21,38.8,2.1
    yield 51.6,52.4,0,-19.8,-1,2.1
    yield 67,100,0,9.6,10.4,2.1
    yield -.35,.35,5.56,2,9.9,.2
    yield .8,38.9,.32,9.65,10.35,.2
    yield 47,48,0,39.7,61,2.1
    yield 47,52.5,0,59.7,60.8,2.1
    for i in range(54):
        v = 39+(53-i)*.38
        yield 51.5,52.5,.2*(i+1),v+.01,v+.37,2.1
    yield 89.8,94,10.8,9.6,10.4,2.1


def faults(m,boxes):
    return check(m,boxes,lanes)
