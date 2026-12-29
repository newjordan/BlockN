"""Porphyra: imperial dye hall astride a stair from basilica to murex port."""
from collections import Counter
from math import pi
import numpy as np
from .historic import sector_mesh
from .sinai import station
from .stone_routes import blocked

SEA = (35,132,149,255)
DYE = [(94,23,100,255),(160,32,85,255),(207,71,68,255)]


def porphyra(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,d,w,l,a,b,role='pier',color=None):
        start = len(c.placements)
        c.ashlar(role,(x,(a+b)/2,z-d),(w,b-a,l),purple=tag)
        if color:
            for p in c.placements[start:]:
                p.material = color
                p.substance = 'glazed-tile'

    bed('entry',0,2,18,4,0,.4,'floor')
    for i in range(45):
        bed(('rise',i),0,4.2+.4*i,8,.4,0,.6+.2*i,'floor')
    for s in (-1,1):
        for i in range(9):
            bed('cheek',s*4.5,5+2*i,1,2,0,2.4+i)
    # Three parallel crypt passages under the five-bay cross.
    for x in (-12,-4,4,12):
        bed(('wall',x),x,36,1,28,0,5)
    for x in (-8,0,8):
        for i in range(28):
            c.arch('window_arch','x',x,z-22.5-i,3.5,5,.5,f'purple.crypt.{x}.{i}',1)
    bed('court',0,36,25,28,9,9.4,'floor')
    for i,(x,d) in enumerate(((0,34),(0,26),(0,42),(-8,34),(8,34))):
        station(c,x,z-d,9.4,i)
        for s in (-1,1):
            # Pleated lengths hanging from the two lateral arch crowns.
            if not x:
                bed('rod',3*s,d,.24,5,13.7,14,'cornice')
                for k in range(12):
                    bed(('silk',i,s,k),3*s+.08*(-1)**k,d-1.65+.3*k,.18,.3,
                        10+.12*(k%3),13.7,'floor',DYE[(k//2+i)%3])
    # Transverse pressure-free leat. Outer piers spring from grade.
    for i in range(-5,6):
        bed(('leg',i),10*i,48,1,3,9.4 if abs(i)<=1 else 0,13)
        if i<5:
            for t in (-1,0,1):
                c.arch('window_arch','x',10*i+5,z-48-t,4.5,13,.5,f'purple.leat.{i}.{t}',1)
    bed('invert',0,48,101,3,18,18.4)
    bed('feed',0,48,101,2,18.4,18.7,'floor',SEA)
    for s in (-1,1):
        for x in (-25.75,25.75):
            bed('lip',x,48+s*1.25,49.5,.5,18.4,19)
    bed('jet',0,49.5,2,1,9.65,18.7,'floor',SEA)
    for j in range(3):
        a,h = 50+18*j,9.4-3*j
        for x in (0,-8,8,-12,12,-15,15,-4,4):
            bed('web',x,a+6,1,12,0,h-.4)
        bed(('landing',j),0,a+6,32,12,h-.4,h,'floor')
        bed(('race',j),0,a+6,2,12,h,h+.25,'floor',SEA)
        for i in range(15):
            y = h-.2*(i+1)
            bed(('step',j,i),0,a+12.2+.4*i,32,.4,0,y,'floor')
            bed('cascade',0,a+12.2+.4*i,2,.4,y,y+.45,'floor',SEA)
        for s in (-1,1):
            bed('curb',s*1.25,a+6,.5,12,h,h+.6)
            bed('rampart',s*15.5,a+6,1,12,h,h+4)
            for k in range(6):
                bed('tooth',s*15.5,a+1+2*k,1,1,h+4,h+5)
            for k in range(6):
                for i in range(32):
                    angle = (i+.5*(k%2))*pi/16
                    mesh = sector_mesh(10*s,z-a-6,3,3.55,angle,angle+pi/16,h+.3*k,h+.3*(k+1))
                    c.mesh('pier' if k<5 else 'cornice',mesh,purple=('vat',j,s,k,i),course=k)
            for i in range(32):
                m = sector_mesh(10*s,z-a-6,.01,3,i*pi/16,(i+1)*pi/16,h,h+1.45)
                c.mesh('floor',m,purple=('bath',j,s,i))
                c.placements[-1].material = DYE[j]
            for k in (-1,1):
                bed('upright',10*s,a+6+4*k,.55,.55,h,h+6)
            bed('beam',10*s,a+6,.5,9,h+6,h+6.5,'cornice')
            for i in range(9):
                bed(('dip',j,s,i),10*s,a+3.6+.6*i,.22,.53,h+1.45,h+6,'floor',DYE[j])
    bed('quay',0,108,40,8,0,.4,'floor')
    bed('sea',0,130,28,36,0,.16,'floor',SEA)
    for s in (-1,1):
        bed(('mole',s),17*s,126,6,28,0,.4,'floor')
        bed('curtain',19.5*s,126,1,28,.4,5)
        for i in range(14):
            bed('tooth',19.5*s,113+2*i,1,1,5,6)
        # Tidal nursery: four open racks of stone perforated trays per mole.
        for i in range(4):
            d = 115+6*i
            for k in range(11):
                bed(('tray',s,i,k),11*s,d-2+.4*k,6,.23,.16,.56,'cornice')
            for k in range(7):
                bed('divider',(8+k)*s,d,.18,4.4,.56,.8)
        bed('guardroom',17*s,144,5,8,0,.4,'floor')
        for k in range(32):
            for i in range(32):
                if (k<7 and i in (6,7,8,9)) or (k in (15,16,17) and i%4==0) or (k>28 and i%2):
                    continue
                angle = i*pi/16
                m = sector_mesh(17*s,z-145,4,5,angle,angle+pi/16,.45*k,.45*(k+1))
                c.mesh('cornice' if k%7==0 else 'pier',m,purple=('tower',s,k,i),course=k)


def route():
    for d in np.arange(.25,4,.5):
        yield 0,-d,.4
    for i in range(45):
        yield 0,-4.2-.4*i,.6+.2*i
    for d in np.arange(22.25,46,.5):
        yield 0,-d,9.4
    for s in (-1,1):
        for x in np.arange(.25,5,.5):
            yield s*x,-45.75,9.4
        for d in np.arange(46,50,.5):
            yield s*5,-d,9.4
        for j in range(3):
            for d in np.arange(.25,12,.5):
                yield s*5,-50-18*j-d,9.4-3*j
            for i in range(15):
                yield s*5,-62.2-18*j-.4*i,9.2-3*j-.2*i
        for d in np.arange(104.25,109,.5):
            yield s*5,-d,.4
        for x in np.arange(5,17,.5):
            yield s*x,-109,.4
        for d in np.arange(109,140,.5):
            yield s*17,-d,.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())


def signature(p):
    d = p.parameters
    if 'purple' in d:
        return d['purple']
    if d.get('sinai')=='cap':
        return 'cap',d['station']
    if d.get('keystone') and str(d.get('opening_id')).startswith(('sinai.','purple.')):
        return d['opening_id']


def required():
    yield from ('court','quay','feed','jet','invert','entry','sea')
    for i in range(45):
        yield 'rise',i
        yield 'step',i//15,i%15
    for i in range(-5,6):
        yield 'leg',i
    for s in (-1,1):
        yield 'mole',s
        for i in range(4):
            for k in range(11):
                yield 'tray',s,i,k
        for j in range(3):
            yield 'race',j
            yield 'landing',j
            for k in range(6):
                for i in range(32):
                    yield 'vat',j,s,k,i
            for i in range(9):
                yield 'dip',j,s,i


def intact(parts):
    counts = Counter(signature(p) for p in parts)
    return (all(counts['cap',i]==288 for i in range(5)) and
            sum(isinstance(k,str) and k.startswith(('purple.','sinai.')) for k in counts)==134 and
            all(counts[k] for k in required()) and
            sum(v for k,v in counts.items() if isinstance(k,tuple) and k[0]=='tower')==1848)
