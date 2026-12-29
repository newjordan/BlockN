"""Suq al-Kitab: a paper bridge terminating in a crossed-rib auction theatre."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .historic import sector_mesh
from .waraq import X, RISE, origin, JADE, OCHRE, PAPER, IRON

GOLD = (240,174,47,255)
INK = (35,58,102,255)


def crossing(m, lay, f, z):
    # Seven river barrels under an open, wind-through drying nave.
    lay('book_bridge',X+47,-.5,24,28,.5,10)
    for i in range(8):
        x = X+33+4*i
        lay('cutwater',x,-6.48,24,1,5.98,10)
        if i:
            for j in range(10):
                m.ring('gallery_arch','x',x-2,z+19.5+j,1.5,f-2.5,.5,
                       f'kitab.water.{i}.{j}',0,1,'river')
        for s in (-1,1):
            v = 24+s*4
            lay('respond',x,0,v,.8,8.6,.8)
            for k in range(2):
                h = 3+3*k
                lay('impost',x,h-.32,v,1.1,.32,1.1,GOLD)
                if i:
                    m.ring('gallery_arch','x',x-2,z+v,1.55,f+h,.45,
                           f'kitab.wind.{s}.{i}.{k}',.6,.8,'air')
        if not i:
            continue
        for s in (-1,1):
            v = 24+s*2.5
            for t in (-1,1):
                lay('upright',x-2+t*1.6,0,v,.14,6.4,.16,IRON)
            for k in range(4):
                h = 1.52+k*1.55
                lay('rod',x-2,h,v,3.2,.1,.14,OCHRE)
                for j in range(4):
                    lay('leaf',x-3.14+.76*j,h-1.32,v,.68,1.32,.06,PAPER)
    for v in (20,28):
        lay('eave',X+47,8.6,v,28.8,.4,1,JADE)
    for j in range(56):
        m.ring('gallery_arch','z',z+24,X+33.25+.5*j,3.6,f+9,.4,
               f'kitab.roof.{j}',0,.5,'air')

    cx,cz = X+77,z+24
    lay('forum',cx,-.5,24,32,.5,32)
    for j in range(16):
        lay('crib',cx,-6.48,9+2*j,32,5.98,1)
    for s in (-1,1):
        for t in (-1,1):
            x,v = cx+s*13.5,24+t*13.5
            lay('bastion',x,0,v,5,14,5)
            for k in range(4):
                lay('corbel',x,14+k*.3,v,5+.32*k,.3,5+.32*k,JADE if k%2 else GOLD)
            for a in range(-2,3):
                for b in range(-2,3):
                    if max(abs(a),abs(b))==2 and not (a+b)%2:
                        lay('merlon',x+1.2*a,15.2,v+1.2*b,.94,1.2,.94)
        for v in (8.5,39.5):
            lay('curtain',cx+6.5*s,0,v,9,5,1)
            for j in range(5):
                lay('merlon',cx+s*(2.5+2*j),5,v,1,1,1)
    # Sixteen horseshoes carry a continuous compression belt. Each chord
    # skips two octagon vertices; the eight crowns leave the axis open.
    half = 12*tan(tau/32)
    for i in range(16):
        start = len(m.placements)
        for t in (-1,1):
            lay('jamb',cx+half,0,12+t*.35,1.25,5.4,.7)
            lay('capital',cx+half,5.4,12+t*.35,1.35,.4,.7,GOLD)
        m.ring('gallery_arch','x',cx,z+12,half-.6,f+5.8,.6,
               f'kitab.door.{i}',3.2-half,1.4,'court')
        m.turn_by(start,tau*i/16,cx,cz)
    for i in range(8):
        start = len(m.placements)
        span = 12*cos(tau/16)
        m.ring('gallery_arch','x',cx,cz-12*sin(tau/16),span-.68,f+10,.68,
               f'kitab.star.{i}',0,.62,'star')
        m.turn_by(start,tau*i/8,cx,cz)

    def wedge(tag,index,j,n,r,R,y,Y,color,shift=0):
        mesh = sector_mesh(cx,cz,r,R,tau*j/n,tau*(j+1)/n,f+y,f+Y,r+shift,R+shift)
        m.mesh('finial',mesh,part=tag,book=index)
        m.placements[-1].material = color

    for j in range(128):
        for k in range(3):
            wedge('belt',(j,k),j+.5*(k%2),128,11.1,13,9+k/3,9+(k+1)/3,GOLD if k!=1 else INK)
        for k in range(32):
            a,b = k*.046,(k+1)*.046
            r = 12.25*cos(a)
            wedge('sky',(j,k),j,128,r,r+.72,10+12.25*sin(a),10+12.25*sin(b),
                  GOLD if not j%8 else INK if k%8 else JADE,12.25*cos(b)-r)
        if 3<=j%32<29:
            for k in range(6):
                for h in range(k+1):
                    wedge('bench',(j,k,h),j,128,4+k,5+k,.38*h,.38*(h+1),JADE if k%2 else OCHRE)
    for j in range(48):
        wedge('oculus',j,j,48,1.16,2,10+12.25*sin(1.472),22.8,GOLD)
    # Manuscripts laid open on four diagonal auction desks.
    for i in range(4):
        start = len(m.placements)
        lay('desk',cx,0,20.9,3,1,.84,INK)
        for j in range(3):
            x = cx+j-1
            lay('binding',x,1,20.9,.92,.06,.68,GOLD)
            for t in (-1,1):
                lay('page',x+t*.214,1.06,20.9,.4,.09,.58,PAPER)
                for k in range(5):
                    lay('script',x+t*.214,1.15,20.7+k*.1,.28,.02,.035,INK)
        m.turn_by(start,tau*(i+.5)/4,cx,cz)


def intact(members):
    c = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            c[t['opening_id']] += 1
        if 'book' in t:
            c[t['part'],t['book']] += 1
        if t.get('part') in ('leaf','binding'):
            c[t['part']] += 1
    keys = [f'kitab.{tag}.{j}' for tag,n in [('roof',56),('door',16),('star',8)] for j in range(n)]
    keys += [f'kitab.water.{i}.{j}' for i in range(1,8) for j in range(10)]
    keys += [f'kitab.wind.{s}.{i}.{k}' for s in (-1,1) for i in range(1,8) for k in range(2)]
    return (all(c[key]==1 for key in keys) and c['leaf']==448 and c['binding']==12 and
            all(c['oculus',j]==1 for j in range(48)) and
            all(c[tag,(j,k)]==1 for j in range(128) for tag,n in [('belt',3),('sky',32)] for k in range(n)) and
            all(c['bench',(j,k,h)]==1 for j in range(128) if 3<=j%32<29 for k in range(6) for h in range(k+1)))


def lanes():
    yield from waraq.lanes()
    yield 16,92,0,23.5,24.5,2.1
    yield 76.5,77.5,0,8,40,2.1
    for i in range(7):
        yield 34.7+4*i,35.3+4*i,0,22,26,2.1


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
