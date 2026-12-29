"""Xàtiva: a paper viaduct to an updraft drying rotunda beyond the stamp mill."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .historic import sector_mesh
from .waraq import X, RISE, origin, JADE, OCHRE, PAPER, IRON


def vents(k,j):
    # Staggered lancets leave continuous radial ribs every sixth stone.
    return k%8 in (2,3,4,5) and j%6 in (2,3) and k<24


def crossing(m,lay,f,z):
    for i in range(7):
        x = X+33+4*i
        lay('breakwater',x,-6.6,24,1,.8,6)
        lay('pile',x,-5.8,24,.9,5.3,4)
        for side in (-1,1):
            lay('upper_pier',x,0,24+side*1.65,.9,2.8,.7)
        for k in range(6):
            upper = k>=4
            y = 2.8 if upper else -3
            v = 24+(-1.65 if k==4 else 1.65) if upper else 22.5+k
            depth = .7 if upper else 1
            lay('abacus',x,y-.32,v,1.28,.32,depth,OCHRE)
            if i<6:
                m.ring('gallery_arch','x',x+2,z+v,1.55,f+y,.45,
                       f'xativa.span.{i}.{k}',.5,depth,'viaduct')
    for side in (-1,1):
        lay('cornice',X+45,5.3,24+side*1.65,24,.4,.85,OCHRE)
    lay('causeway',X+45,-.5,24,24,.5,4)
    for s in (-1,1):
        lay('guard',X+45,0,24+s*1.8,24,1,.4)
        for i in range(12):
            lay('tooth',X+34+2*i,1,24+s*1.8,.95,.6,.4)
    cx,cz = X+69,z+24
    lay('parvis',cx,-.5,24,24,.5,24)
    for i in range(12):
        lay('sleeper',cx,-6.6,13+2*i,24,6.1,.95)
    for s in (-1,1):
        lay('rampart',cx,0,24+s*11.6,24,3,.8)
        for q in (-1,1):
            x = cx+10.5*q
            lay('tower',x,0,24+10*s,3,10,3)
            for a in (-1,1):
                for b in (-1,1):
                    lay('merlon',x+a,10,24+10*s+b,1,1,1)
    half = 9*tan(tau/32)
    for i in range(16):
        start = len(m.placements)
        lay('drum',cx+half,0,15,.8,7,1)
        for k in range(2):
            y = 1.45+3.5*k
            lay('capital',cx+half,y-.3,15,.98,.3,1.1,OCHRE)
            m.ring('gallery_arch','x',cx,cz-9,half-.4,f+y,.4,
                   f'xativa.drum.{i}.{k}',2.05-half,1,'lantern')
        m.turn_by(start,tau*i/16,cx,cz)
    def stone(tag,index,mesh,color):
        m.mesh('finial',mesh,part=tag,dryer=index)
        m.placements[-1].material = color
    for j in range(96):
        t,u = j*tau/96,(j+1)*tau/96
        stone('belt',j,sector_mesh(cx,cz,8.35,9.8,t,u,f+7,f+7.6),OCHRE)
        for k in range(28):
            if vents(k,j):
                continue
            a,b = k*.05,(k+1)*.05
            r,R = 8.6*cos(a),8.6*cos(b)
            thick = .96 if j%6==0 else .65
            stone('lattice',(k,j),sector_mesh(cx,cz,r,r+thick,t,u,f+7.6+10*sin(a),
                  f+7.6+10*sin(b),R,R+thick),OCHRE if not j%6 or k%8==0 else JADE)
    # Four aisles between groups of three drying frames. Sheets hang in three lifts.
    for i in range(16):
        if not i%4:
            continue
        start = len(m.placements)
        for x in (-1,1):
            lay('post',cx+x,0,18,.14,5,.16,IRON)
        for k in range(3):
            y = 1.65+1.6*k
            lay('line',cx,y,18,2,.1,.12,OCHRE)
            for j in range(3):
                x = cx+.58*(j-1)
                mesh = m.plate([(-.26,f+y-1.35),(.26,f+y-1.35),(.26,f+y),(-.26,f+y)],.05,'x',x,z+18)
                stone('folio',(i,k,j),mesh,PAPER)
        m.turn_by(start,tau*i/16,cx,cz)


def intact(members):
    count = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            count[t.get('opening_id')] += 1
        if 'dryer' in t:
            count[t['part'],t['dryer']] += 1
    return (all(count[f'xativa.{tag}.{i}.{k}']==1 for tag,n in [('span',6),('drum',16)]
                for i in range(n) for k in range(6 if tag=='span' else 2)) and
            all(count['belt',j]==1 for j in range(96)) and
            all(count['lattice',(k,j)]==int(not vents(k,j)) for k in range(28) for j in range(96)) and
            all(count['folio',(i,k,j)]==1 for i in range(16) if i%4 for k in range(3) for j in range(3)))


def lanes():
    yield from waraq.lanes()
    yield 16,80,0,23.5,24.5,2.1
    yield 68.5,69.5,0,14,34,2.1


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
