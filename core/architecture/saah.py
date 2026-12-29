"""Dar al-Saah: the water court of the hours."""
from collections import Counter
from math import cos, sin, tau
from . import waraq
from .waraq import X, RISE, origin, inlet, JADE, OCHRE, IRON, sector_mesh, hull
from .fidda import octagon, ROAD, BLUE, GOLD


def compose(m):
    z, f = origin(m), m.y_f+RISE

    groups = Counter()

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(X+x,f+y+h/2,z+v),(w,h,d),part=tag)
        if tag in CLOCK:
            groups[tag] += 1
            for j,p in enumerate(m.placements[start:]):
                p.parameters['assembly'] = (groups[tag],j,len(m.placements)-start)
                p.parameters['seat_at'] = p.position
        if color:
            for p in m.placements[start:]:
                p.material = color

    def piece(tag,index,mesh,color):
        m.mesh('finial',mesh,part=tag,saah=index)
        m.placements[-1].material = color

    lay('entry',14,-RISE,7.5,38,RISE,9)
    inlet(m,z,f,lambda t,x,*args: lay(t,x-X,*args),'saah.feed')
    # Seven bays below a three-way distribution channel.
    for i in range(8):
        x = 4*i
        lay('fork_pier',x,0,10,1,3.1,1.4)
        if i:
            m.ring('gallery_arch','x',X+x-2,z+10,1.5,f+3.1,.4,f'saah.fork.{i}',0,1.4,'division')
    lay('bed',14,5,10,29.4,.4,1.4)
    lay('joint',0,5,9.15,1.2,.56,.3,JADE)
    lay('canal',14,5.4,10,28.8,.16,1.4,JADE)
    lay('coping',14,5.4,9.42,26.8,.5,.24,OCHRE)
    for s in (-1,1):
        lay('coping',14+s*7,5.4,10.58,12.8,.5,.24,OCHRE)
        lay('end',14+s*14.55,5.4,10,.3,.5,1.4,OCHRE)
    lay('spout',14,5,12.1,1.2,.4,2.8)
    lay('supply',14,5.4,12.1,.8,.16,2.8,JADE)
    for s in (-1,1):
        lay('lip',14+s*.5,5.4,12.1,.2,.5,2.8,OCHRE)
    lay('jet',14,2.6,13.55,.36,2.96,.1,JADE)
    lay('court',14,-RISE,28,16,RISE,32)
    lay('dais',14,-RISE,56,22,RISE,24)
    for side in (-1,1):
        x = 14+side*14
        lay('outlet',x,0,11.35,1.2,5.4,1.3)
        lay('branch',x,5.4,11.35,.8,.16,1.3,JADE)
        for i in range(4):
            y,v = -i,16+8*i
            lay('orchard',x+side,-RISE,v,10,RISE+y,8)
            lay('pool',x,y,v,2,.25,8,JADE)
            lay('veil',x,y+.25,v-3.95,.8,1 if i else 5.31,.1,JADE)
            lay('rampart',x+5.5*side,y,v,1,4,8)
            for k in range(4):
                lay('merlon',x+5.5*side,y+4,v-3+2*k,1,1,1)
            for s in (-1,1):
                lay('kerb',x+s*1.15,y,v,.3,.45,8,OCHRE)
                for j in (-2,2):
                    a,b = x+3*s,v+j
                    lay('planter',a,y,b,2,.52,2,BLUE)
                    lay('bole',a,y+.52,b,.32,2,.32,IRON)
                    for k in range(8):
                        u = k*tau/8
                        key = side,i,s,j,k
                        for level in range(3):
                            h = f+y+1.9+.66*level
                            r = 1.4-.3*level
                            piece('citrus',key+(level,),sector_mesh(X+a,z+b,.01,r,u,u+tau/8,h,h+.66,.01,r-.3),
                                  (52,119+6*k,68,255))
                        lay('orange',a+1.32*cos(u),y+2,b+1.32*sin(u),.24,.24,.24,(249,140,24,255))
            for k in range(6):
                h = y+(5-k)/6 if i else 0
                lay('stair',x-side*5,-RISE,v-3.8+.4*k,2,RISE+h,.4)
            lay('walk',x-side*5,-RISE,v+1.2,2,RISE+y,5.6)
        lay('endwall',x,-RISE,44.5,10,8,1)
        # Arcaded retaining gallery frames the throne approach.
        for i in range(6):
            a = 14+side*7
            lay('column',a,0,23+4*i,.8,4,.8)
            if i:
                m.ring('gallery_arch','z',z+21+4*i,X+a,1.6,f+4,.4,f'saah.walk.{side}.{i}',.4,.8,'court')
        lay('string',a,6.4,33,1,.7,21,BLUE)
    clock(m,lay,piece,f,z)
    octagon(m,lambda t,x,y,*args: lay(t,x,y-ROAD,*args),piece,f,z,'saah')
    for i in range(4):
        lay('throne',14,.2*i,60,6-i,.2,4-.6*i,BLUE)
    lay('seat',14,.8,60,2,.6,1,GOLD)
    lay('back',14,1.4,60.4,2,2,.2,GOLD)


def clock(m,lay,piece,f,z):
    for s in (-1,1):
        x = 14+s*3
        lay('shaft',x,0,16,2,30,7)
        for k in range(6):
            lay('band',x,4.6+4*k,16,2.3,.4,7.3,BLUE)
    for i in range(7):
        m.ring('gallery_arch','x',X+14,z+13+i,2,f+24,.6,f'saah.crown.{i}',.5,1,'hours')
    lay('crown',14,27.1,16,4,2.9,7)
    for x in range(11,18,2):
        for v in (13,19):
            lay('tooth',x,30,v,1,1.6,1)
    # Open tank, rising float, continuous loop over a high sheave and weighted index.
    for s in (-1,1):
        lay('tank',14,0,15+s*1.9,4,4,.2,BLUE)
    lay('water',14,0,15,4,2.6,3.6,JADE)
    lay('pontoon',14,2.6,15,2,.4,2,GOLD)
    lay('clock_axle',14,22.85,16,4,.3,.3,IRON)
    for i in range(36):
        u = tau*i/36
        piece('pulley',i,hull([(X+14+x,f+23+r*sin(t),z+16+r*cos(t))
             for x in (-.3,.3) for r in (.14,1) for t in (u,u+tau/36)]),GOLD)
    for i in range(12):
        lay('hour',15.7,10+i,17,.6,.12,.5,GOLD)
    lay('line',14,3,15,.08,20,.08,IRON)
    lay('line',14,16,17,.08,7,.08,IRON)
    lay('index',14.5,15.8,17,1.8,.2,.3,GOLD)
    lay('weight',14,14.6,17,.8,1.2,.8,BLUE)


CLOCK = dict(pontoon=1,jet=1,line=2,index=1,weight=1,hour=12,clock_axle=1,veil=8)


def intact(members):
    c = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            c[t['opening_id']] += 1
        if 'saah' in t:
            c[t['part'],t['saah']] += 1
        if 'assembly' in t and t.get('part') in CLOCK:
            group,j,n = t['assembly']
            if tuple(p.position) != tuple(t['seat_at']):
                return False
            c[t['part'],group] += 1
            if not j:
                c[t['part'],group] -= n
                c[t['part']] += 1
    keys = ['saah.feed']+[f'saah.fork.{i+1}' for i in range(7)]+[f'saah.crown.{i}' for i in range(7)]
    keys += [f'saah.walk.{s}.{i}' for s in (-1,1) for i in range(1,6)]
    keys += [f'saah.rib.{i}' for i in range(8)]+[f'saah.arc.{i}.{k}' for i in range(8) for k in range(2)]
    return (all(c[key]==1 for key in keys) and all(c['pulley',i]==1 for i in range(36)) and
            all(c[tag]==n and all(not c[tag,i+1] for i in range(n)) for tag,n in CLOCK.items()) and
            all(c['citrus',(a,i,b,j,k,l)]==1 for a in (-1,1) for i in range(4)
                for b in (-1,1) for j in (-2,2) for k in range(8) for l in range(3)) and
            all(c['belt',j]==1 and all(c['shell',(j,k)]==1 for k in range(24)) for j in range(96)))


def lanes():
    yield -4,-3,0,0,6,2.1
    yield -4,24,0,5.5,6.5,2.1
    yield 13,15,0,21,57,2.1
    yield 9,19,0,21,22,2.1
    yield -.3,.3,5.56,1.95,12,.2
    yield 0,28,5.56,9.75,10.25,.2
    yield 27.7,28.3,5.56,10,12,.2
    yield 13.7,14.3,5.56,10,13.5,.2
    for s in (-1,1):
        x = 14+14*s
        a = 14+4.8*s
        yield a-.55,a+.55,0,6,22,2.1
        a = x-s*5
        yield a-.55,a+.55,0,11.1,12,2.1
        for i in range(4):
            v = 12+8*i
            yield x-.8,x+.8,.25-i,v+.1,v+8,.2
            for k in range(6):
                yield a-.55,a+.55,(5-k)/6-i if i else 0,v+.4*k,v+.4*(k+1),2.1
            yield a-.55,a+.55,-i,v+2.4,v+8,2.1


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
