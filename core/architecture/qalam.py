"""Dar al-Qalam: two serial rag mills beneath a fortified scribal rotunda."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .waraq import X, origin, RISE, PAPER, IRON, JADE, OCHRE, inlet, sector_mesh
from .mizan import GOLD, BLUE


MILLS = ((18, 1.36), (38, -2.84))


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(X+x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def piece(tag,index,mesh,color):
        m.mesh('finial',mesh,part=tag,qalam=index)
        m.placements[-1].material = color

    lay('mat',-3,-.4,4,4,.4,2)
    lay('entry',7,-RISE,6.6,24,RISE,3.2)
    inlet(m,z,f,lambda t,x,*args: lay(t,x-X,*args),'qalam.feed')
    for start,n,base,sign in [(8.2,8,0,1),(24,21,1.36,-1)]:
        for i in range(n):
            y = base+sign*(i+1)*(.17 if sign==1 else .2)
            v = start+.4*i+.2
            lay('step',17,y-.2,v,4,.2,.4,OCHRE)
            lay('bed',17,-RISE,v,4,RISE+y-.2,.4)
            lay('cheek',18.8,y,v,.4,1,.4,BLUE)
    for j,(v,y) in enumerate(MILLS):
        end = 24 if not j else 46
        start = 11.4 if not j else 32.4
        lay('workfloor',9.9,-RISE,(start+end)/2,18.2,RISE+y,end-start)
        lay('bank',-1.4,-RISE,v,1.2,RISE+y,12)
        lay('wheelbed',0,-RISE,v,1.6,RISE+y,4.2)
        if not j:
            lay('discharge',0,-RISE,22.05,1.6,RISE+y-.16,3.9)
        else:
            lay('discharge',0,-RISE,43.05,1.6,RISE+y,5.9)
        # The upper flume stops short of the wheel; its discharge feeds the next sill.
        a = 20.1 if j else 9
        b = v-2.1
        bottom = -RISE
        if not j:
            lay('headwall',0,bottom,(a+b)/2,1.4,y+4.04-bottom,b-a)
        else:
            lay('sill',0,-RISE,28.2,1.4,RISE+1.2,8.4)
            lay('headwall',0,y,34.15,1.4,4.04,3.5)
        lay('flume',0,y+4.04,(a+b)/2,.8,.16,b-a,JADE)
        for s in (-1,1):
            lay('lip',s*.53,y+4.04,(a+b)/2,.26,.5,b-a,OCHRE)
        lay('chute',0,y+2.1,v-2.07,.8,2.1,.06,JADE)
        def local(tag,x,h,u,*args):
            lay(tag,x-X,y+h,v+u-28,*args)
        def machine(tag,i,mesh,color):
            piece(tag,(j,i),mesh,color)
        waraq.stamp_hall(m,local,machine,f+y,z+v-28,f'qalam.{j}')
    # Barrel tailrace culvert. A crenellated redoubt rides its crown.
    lay('outfall',0,-RISE,60,4,RISE-3.25,28)
    lay('tailwater',0,-3.25,60,3.9,.16,28,JADE)
    lay('runoff',0,-2.84,43.05,.8,.16,5.9,JADE)
    for x,w in [(-3,2),(11,18)]:
        lay('rock',x,-RISE,58,w,RISE-2.84,24)
    for i in range(48):
        m.ring('gallery_arch','x',X,z+46.25+.5*i,2,f-2.8,.4,f'qalam.drain.{i}',0,.5,'drain')
    for side in (-1,1):
        lay('springer',side*2.2,-2.84,58,.4,.04,24)
    lay('deck',0,-.4,58,4,.4,24)
    for i in range(12):
        lay('dais',10,-2.84,47+2*i,16,2.84,2)
    for i in range(15):
        lay('stair',16,-2.84,40.2+.4*i,3,(i+1)*2.84/15,.4,OCHRE)
    for x in (-2.5,18.5):
        for v in (47.5,68.5):
            lay('bastion',x,-2.84,v,3,14.84,3)
            for s in (-1,1):
                for t in (-1,1):
                    lay('merlon',x+s,12,v+t,1,1,1)
    cx,cz = X+9,z+58
    half = 8*tan(tau/24)
    for i in range(12):
        start = len(m.placements)
        lay('column',9+half,0,50,1,9.6,1)
        for k in range(2):
            y = 3+4*k
            lay('cap',9+half,y-.4,50,1.12,.4,1.12,GOLD)
            m.ring('gallery_arch','x',cx,cz-8,half-.5,f+y,.5,f'qalam.arc.{i}.{k}',.45,1,'scribe')
        lay('spandrel',9,9.6,50,2*half,.4,1,BLUE)
        m.turn_by(start,tau*i/12,cx,cz)
        start = len(m.placements)
        m.ring('gallery_arch','x',cx,cz-4,6.45,f+10,.48,f'qalam.star.{i}',0,.45,'star')
        m.turn_by(start,tau*i/12,cx,cz)
    for j in range(96):
        u = tau*j/96
        piece('belt',j,sector_mesh(cx,cz,7.2,8.9,u,u+tau/96,f+10,f+10.5),OCHRE)
        for k in range(30):
            a,b = k*.048,(k+1)*.048
            r,R = 8*cos(a),8*cos(b)
            t = u+(k%2)*tau/192
            piece('shell',(j,k),sector_mesh(cx,cz,r,r+.62,t,t+tau/96,f+10.5+8*sin(a),f+10.5+8*sin(b),R,R+.62),
                  GOLD if min((j-k)%16,(j+k)%16)<2 else BLUE)
    for s in (-1,1):
        for j in range(6):
            x,v = 5.25+j*1.5+(-.65 if j<3 else .65),58+s*3
            lay('desk',x,0,v,1.25,.9,1,IRON)
            lay('folio',x,.9,v,.84,.05,.78,PAPER)
            for k in range(6):
                lay('ink',x,.95,v-.25+.1*k,.65-.04*(k%3),.02,.025,BLUE)


def intact(members):
    c = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            c[t['opening_id']] += 1
        if 'qalam' in t:
            c[t['part'],t['qalam']] += 1
    keys = ['qalam.feed']+[f'qalam.drain.{i}' for i in range(48)]
    keys += [f'qalam.star.{i}' for i in range(12)]+[f'qalam.arc.{i}.{k}' for i in range(12) for k in range(2)]
    for j in range(2):
        keys += [f'qalam.{j}.line.{v}.{i}' for v in (24,32) for i in range(1,5)]
        keys += [f'qalam.{j}.roof.{i}' for i in range(32)]
        for tag,n in [('spindle',4),('float',24),('felloe',24),('arm',24),('cam',12),('pestle',12),('shoe',12),('tappet',12)]:
            if any(c[tag,(j,i)] != (2 if tag in ('felloe','arm') else 1) for i in range(0,n,3 if tag=='arm' else 1)):
                return False
    return all(c[key]==1 for key in keys) and all(c['belt',j]==1 and all(c['shell',(j,k)]==1 for k in range(30)) for j in range(96))


def lanes():
    yield -4,-3,0,3,6,2.1
    yield -4,18,0,5.5,6.5,2.1
    yield 16,17,0,6,8.2,2.1
    for a,n,y,h in [(8.2,8,0,.17),(24,21,1.36,-.2),(40,15,-2.84,2.84/15)]:
        for i in range(n):
            yield 16,17,y+h*(i+1),a+i*.4,a+(i+1)*.4,2.1
    for v,y in MILLS:
        yield 3,17,y,v-2.5,v-1.5,2.1
        yield 16,17,y,11.4 if v==18 else 32.4,24 if v==18 else 40,2.1
    yield 16,17,0,46,49,2.1
    yield 8.5,17,0,48,49,2.1
    yield 8.5,9.5,0,48,64,2.1
    yield 4,14,0,57,59,2.1
    for a,b,y in [(1.95,15.88,5.56),(20.1,35.88,1.36),(40.1,46,-2.68),(46,74,-3.09)]:
        yield -.36,.36,y,a,b,.2


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
