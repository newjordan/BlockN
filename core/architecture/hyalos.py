"""Hyalos: alternating glass furnaces and lehrs below a nine-cupola tessera market."""
from math import cos, sin, pi
import numpy as np
from .historic import sector_mesh
from .sinai import station
from .stone_routes import blocked


GLASS = [(31,145,153,255),(234,164,48,255),(49,69,148,255),(174,49,43,255)]


def hyalos(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,d,w,l,a,b,role='pier',color=None):
        start = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),glass=tag)
        if color:
            for p in c.placements[start:]:
                p.material = color
                p.substance = "glazed-tile"

    bed('court',0,5,32,10,0,.4,'floor')
    bed('race',0,44,4,68,0,.18,'floor',GLASS[0])
    for s in (-1,1):
        bed('bank',2.25*s,44,.5,68,0,.4)
    for j in range(3):
        a,h,s = 10+16*j,.4+3*j,(-1)**j
        for t in (-1,1):
            if j:
                for x in (3,5.5,8,11,14,15.5):
                    bed('web',t*x,a+8,1,16,0,h-.4)
            bed(('terrace',j,t),9.25*t,a+8,13.5,16,h-.4,h,'floor')
            bed('wall',15.5*t,a+8,1,16,h,h+6)
            for i in range(8):
                bed('tooth',15.5*t,a+1+2*i,1,1,h+6,h+7.2)
            for i in range(15):
                bed(('rise',j,t,i),4.25*t,a+10.2+.4*i,3.5,.4,h,h+.2*(i+1),'floor')
            bed('rail',2.7*t,a+5,.4,10,h,h+1)
        # Two checkerwork heat stores below a perforated working drum.
        x,d = 10.5*s,a+6
        for t in (-1,1):
            for k in range(5):
                for i in range(-2,3):
                    u,v = (i*.42,0) if k%2 else (0,i*.42)
                    bed(('checker',j,t,k,i),x+u,d+t*1.15+v,
                        .21 if k%2 else 2,2 if k%2 else .21,h+k*.32,h+(k+1)*.32)
        bed(('melt',j),x,d,3.8,3.8,h+1.6,h+2,'floor',(255,93,21,255))
        # Each pair of throat radii describes a real tapered masonry course.
        radii = [3.4]*10+[3.4-.26*k for k in range(1,11)]+[.8]*(10+3*j)+[1,1]
        for k,(r,R) in enumerate(zip(radii,radii[1:])):
            for i in range(24):
                if (k in (1,2,3,5,6,7) and i%6 in (0,5)) or (k==len(radii)-2 and i%2):
                    continue
                angle = (i+.5*(k%2)) * pi/12
                m = sector_mesh(x,z-d,r,r+.65,angle,angle+pi/12,h+.5*k,h+.5*(k+1),R,R+.65)
                c.mesh('cornice' if k%4==0 else 'pier',m,glass=('shell',j,k,i),course=k)
        # Opposite arcade: three bays, each sheltering four glass sheets on a cooling bench.
        for i in range(4):
            for u in (7,14):
                bed(('post',j,u,i),-s*u,a+2+4*i,1,1,h,h+5)
                if i<3:
                    c.arch('window_arch','z',z-a-4-4*i,-s*u,1.5,h+3,.5,f'glass.lehr.{j}.{u}.{i}',1)
            if i<3:
                bed(('bench',j,i),-s*12,a+4+4*i,2,3,h,h+.9)
                for k in range(4):
                    bed(('pane',j,i,k),-s*12,a+3.1+4*i+.6*k,1.8,.14,h+.9,h+2.8,'floor',GLASS[(j+k)%4])
        for i in range(13):
            c.arch('window_arch','x',-10.5*s,z-a-2-i,3,h+5,.5,f'glass.roof.{j}.{i}',1)
        bed('coping',-10.5*s,a+8,8,13,h+8.5,h+8.8,'roof')
    # Three parallel barrel vaults carry the market; water plunges through the central one.
    for x in (-12,-4,4,12):
        bed(('abutment',x),x,70,1,24,0,5)
    for x in (-8,0,8):
        for i in range(24):
            c.arch('window_arch','x',x,z-58.5-i,3.5,5,.5,f'glass.cellar.{x}.{i}',1)
    bed('deck',0,70,25,24,9,9.4,'floor')
    for s in (-1,1):
        bed('guard',s*12.25,70,.5,24,9.4,10.5)
        bed('guard',0,70+11.75*s,5,.5,9.4,10.5)
    for j in range(3):
        for i,x in enumerate((-8,0,8)):
            d = 62+8*j
            station(c,x,z-d,9.4,3*j+i)
            for t in (-1,1):
                bed(('stall',i,j,t),x,d+t*1.8,4,1,9.4,10.2)
                for k in range(13):
                    for q in range(5):
                        index = ((k-6)**2+(q-2)**2+i+j)%4
                        bed(('tile',i,j,t,k,q),x+.3*(k-6),d+t*1.8,.29,.7,
                            10.2+.29*q,10.49+.29*q,'floor',GLASS[index])
    for k in range(6):
        bed(('pier',k),0,78.5+8*k,5,1,0,2)
        if k<5:
            for i in range(-2,3):
                c.arch('window_arch','z',z-82.5-8*k,i,3.5,2,.5,f'glass.feed.{k}.{i}',1)
    bed('invert',0,98.5,5,41,6,6.4)
    bed('feed',0,98.5,4,41,6.4,6.7,'floor',GLASS[0])
    bed('fall',0,77.8,4,.4,.18,6.7,'floor',GLASS[0])
    for s in (-1,1):
        bed('lip',s*2.25,98.5,.5,41,6.4,7)


def route():
    for s in (-1,1):
        for d in np.arange(.25,10,.5):
            yield s*4,-d,.4
        for j in range(3):
            a,h = 10+16*j,.4+3*j
            for i in range(20):
                yield s*4,-a-.25-.5*i,h
            for i in range(15):
                yield s*4,-a-10.2-.4*i,h+.2*(i+1)
            if s==-(-1)**j:
                for x in np.arange(4,10,.5):
                    yield s*x,-a-4,h
                for d in np.arange(3,14,.5):
                    yield s*10,-a-d,h
        for d in np.arange(58.25,81,.5):
            yield s*4,-d,9.4
    for d in (62,70,78):
        for x in np.arange(-11,11.1,.5):
            yield x,-d,9.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())


def signature(p):
    d = p.parameters
    if 'glass' in d:
        return d['glass']
    if d.get('sinai')=='cap':
        return 'cap',d['station']
    if d.get('keystone') and str(d.get('opening_id')).startswith(('sinai.','glass.')):
        return d['opening_id']


def intact(parts):
    from collections import Counter
    counts = Counter(signature(p) for p in parts)
    return (all(counts['cap',i]==288 for i in range(9)) and
            sum(isinstance(k,str) and k.startswith(('glass.','sinai.')) for k in counts)==190 and
            all(counts[k] for k in ('race','feed','fall','deck','invert','court')) and
            all(counts['pier',i] for i in range(6)) and
            all(counts['abutment',x] for x in (-12,-4,4,12)) and
            all(counts['rise',j,s,i] for s in (-1,1) for j in range(3) for i in range(15)) and
            all(counts['pane',j,i,k] for j in range(3) for i in range(3) for k in range(4)) and
            all(counts['melt',j] and sum(v for k,v in counts.items() if isinstance(k,tuple)
                and k[:2]==('shell',j))==24*(31+3*j)-60 for j in range(3)))
