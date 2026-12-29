"""Naustathmos: three graving chambers behind a fortified water bridge."""
from collections import Counter
from math import pi
import numpy as np
from trimesh.creation import cylinder
from .historic import sector_mesh
from .sinai import station
from .stone_routes import blocked


DOCKS = (-16, 0, 16)


def naustathmos(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,v,w,d,a,b,role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),yard=tag)

    def rod(tag,a,b,r,color=(177,100,51,255)):
        m = cylinder(r,segment=np.array([a,b])+[0,0,z],sections=10)
        c.mesh('cornice',m,yard=tag)
        c.placements[-1].material = color

    bed('entry',0,-1,12,2,0,.4,'floor')
    for k in range(20):
        bed(('rise',k),0,-2.2-.4*k,10,.4,0,.6+.2*k,'floor')
    bed('mole',0,-12,60,4,0,4.4,'floor')
    # The stepped altar ledges narrow to a dry keel lane. The middle
    # chamber is left empty to show the blocks before a hull is laid.
    for x in DOCKS:
        bed(('sole',x),x,-37.5,12,47,0,.4,'floor')
        for k in range(20):
            bed(('down',x,k),x,-14.2-.4*k,5,.4,.4,4.4-.2*k,'floor')
        for s in (-1,1):
            for i in range(5):
                bed(('altar',x,s,i),x+s*(3.75+.5*i),-30,.5,32,.4,1.2+.8*i,'floor')
        for i in range(19):
            v = -24-i
            bed(('block',x,i),x,v,1.5,.65,.4,1.05,'platform')
            if not x:
                continue
            scale = 1-.78*((i-9)/9)**2
            rod(('keel',x,i),(x,1.19,v-.5),(x,1.19,v+.5),.16)
            for s in (-1,1):
                profile = [(x+s*w*scale,y,v) for w,y in [(0,1.19),(1.55,1.7),(2.65,3),(2.95,5.35)]]
                for j,(a,b) in enumerate(zip(profile,profile[1:])):
                    rod(('frame',x,i,s,j),a,b,.115)
                if i:
                    last = 1-.78*((i-10)/9)**2
                    rod(('wale',x,i,s),profile[-1],(x+s*2.95*last,5.35,v+1),.13)
        # Raised sluice leaves hung between paired rack guides.
        for k in range(10):
            bed(('leaf',x,k),x,-44,11,.45,6+.4*k,6.4+.4*k,'cornice')
        for s in (-1,1):
            bed('guide',x+s*5.75,-44,.5,1.5,4.4,13)
            rod(('chain',x,s),(x+s*4,10,-44),(x+s*4,13,-44),.095)
        bed(('head',x),x,-44,12,1,13,13.6,'cornice')
        for lane in range(9):
            c.arch('window_arch','x',x,z-52.5-lane,5.5,5.9,.6,f'naustathmos.{x}.{lane}',1)
        for s in (-1,1):
            bed('spring',x+5.75*s,-56.5,.5,9,.4,5.9)
    for x in (-24,-8,8,24):
        bed('quay',x,-37.5,4,47,0,4.4,'floor')
        bed('buttress',x,-56.5,4,9,4.4,12)
        bed('tower',x,-44,4,6,4.4,16)
        for s in (-1,1):
            bed('battlement',x,-44+2.7*s,4,.6,16,17)
            for j in range(3):
                bed('tooth',x-1.5+1.5*j,-44+2.7*s,.8,.6,17,18)
        for i in range(9):
            bed('bollard',x+1.55,-16-3*i,.65,.65,4.4,5.3)
    for s in (-1,1):
        bed('bank',28*s,-37.5,4,47,0,4.4,'floor')
        for k in range(40):
            bed(('watch',s,k),28*s,-36.2-.4*k,4,.4,4.4,4.6+.2*k,'floor')
        bed('landing',28*s,-56.5,4,9,4.4,12)
    bed('deck',0,-56.5,60,9,12,12.4,'floor')
    bed('rail',0,-60.7,60,.6,12.4,13.5)
    for k in range(30):
        bed('merlon',2*k-29,-60.7,1,.6,13.5,14.6)
    # Continuous high-level watercourse behind the exchange.
    for s in (-1,1):
        bed('flume',s*15,-59.5,30,1.5,12.4,12.65,'floor')
        for t in (-1,1):
            bed(('lip',s,t),s*15,-59.5+t*.6,30,.3,12.65,13.35)
        for k in range(30):
            bed('water',s*(.5+k),-59.5,1,.9,12.65,13,'floor')
            c.placements[-1].material = (46,143,161,255)
    station(c,0,z-55,12.4,0)
    for s in (-1,1):
        for i in range(7):
            for j in range(12):
                m = sector_mesh(0,z-55+s*1.78,.39,.86,j*pi/6,(j+1)*pi/6,12.4+.18*i,12.58+.18*i)
                c.mesh('cornice',m,yard=('coil',s,i,j))
                c.placements[-1].material = (204,144,69,255)


def intact(parts):
    counts = Counter()
    keys = set()
    for p in parts:
        d = p.parameters
        tag = d.get('yard')
        if isinstance(tag,tuple):
            counts[tag[0]] += 1 if tag not in counts else 0
            counts[tag] += 1
        if d.get('sinai')=='cap':
            counts['cap'] += 1
        if d.get('keystone') and str(d.get('opening_id')).startswith(('sinai.','naustathmos.')):
            keys.add(d['opening_id'])
    return len(keys)==31 and all(counts[t]==n for t,n in dict(
        cap=288,rise=20,sole=3,down=60,altar=30,block=57,keel=38,frame=114*2,
        wale=72,leaf=30,chain=6,head=3,watch=80,lip=4,coil=168).items())


def route():
    for k in range(20):
        yield 0,-2.2-.4*k,.6+.2*k
    for x in np.arange(-28,28.1,.5):
        yield x,-12,4.4
        yield x,-55,12.4
    for x in DOCKS:
        for k in range(20):
            yield x+1.6,-14.2-.4*k,4.4-.2*k
        for v in np.arange(22.25,59,.5):
            yield x+(1.6 if v<23 else 3.3 if x else 1.6),-v,.4
    for s in (-1,1):
        for v in np.arange(12,36,.5):
            yield s*28,-v,4.4
        for k in range(40):
            yield s*28,-36.2-.4*k,4.6+.2*k
        for v in np.arange(52.25,55,.5):
            yield s*28,-v,12.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())
