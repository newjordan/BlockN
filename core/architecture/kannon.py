"""Kannon pilgrimage hall — two external helical cloisters, three sanctuary stops."""
from math import pi, tan
from functools import lru_cache
import numpy as np
from core.architectural_geometry import extrude_profile
from .kaidanin import fan
from .kigumi import block, mitesaki, wedged_bent
from .kyozo import turn
from .yumedono import sector, drum, SPLAY

T = tan(pi/32)
PITCH = 8/31


@lru_cache(None)
def blanks(r):
    # Hooked steps resist withdrawal; the cross key closes both housings.
    end = r*T
    seam = [(-.42,.14),(-.42,-.04),(-.29,-.04),(-.29,.025),
            (-.065,.025),(-.065,.085),(.065,.085),(.065,.025),
            (.29,.025),(.29,-.04),(.42,-.04),(.42,-.14)]
    under = [(-end,.14),*seam,(-end,-.14)]
    over = [(end,.14),*seam,(end,-.14)]
    # Bottom of the housing is in the other leaf.
    under[6:8] = [(-.065,-.075),(.065,-.075)]
    return extrude_profile(under,.22),extrude_profile(over,.22)


def scarf(r,y,rise):
    a,b = blanks(r)
    for name,m in [('heel',a.copy()),('hook',b.copy()),('crosskey',block(-.065,.065,-.075,.085,-.18,.18))]:
        v = m.vertices
        ends = abs(v[:,0])>1
        v[ends,0] *= (r-v[ends,2])/r
        v[:,1] += y+rise*v[:,0]/(2*T*np.where(ends,r-v[:,2],r))
        yield name,m.apply_translation([0,0,-r])


def strip(a,b,y,h,rise,left=-1,right=1):
    m = sector(a,b,y,y+h,left,right)
    v = m.vertices
    v[:,0] *= T/SPLAY
    v[:,1] -= rise*v[:,0]/(2*T*v[:,2])
    return m


def flight(i):
    gate = i%32==0
    rise = 0 if gate else PITCH
    y = 1+8*(i//32)+(max(0,i%32-1)*PITCH)+rise/2
    for j in range(16):
        yield 'walk',strip(20,24,y-.14,.14,rise,j/8-1,(j+1)/8-1)
    for r in (20.2,22,23.8):
        yield 'runner',strip(r-.12,r+.12,y-.46,.32,rise)
    for r in (20.2,23.8):
        if gate and (r<22 or i==0):
            continue
        yield from scarf(r,y+1.09,rise)
        for j in range(12):
            t = (j-5.5)/6
            yield 'baluster',strip(r-.05,r+.05,y,.95,rise,t-.02,t+.02)
    if gate:
        for j in range(16):
            yield 'landing',block(j*.175-1.4,j*.175-1.225,y-.14,y,-20,-15.5)
        for x in (-1.28,0,1.28):
            yield 'joist',block(x-.12,x+.12,y-.46,y-.14,-20,-15.5)
        for x in (-1.28,1.28):
            yield 'guard',block(x-.09,x+.09,y+.92,y+1.12,-20,-15.5)
            for j in range(14):
                yield 'baluster',block(x-.05,x+.05,y,y+.92,-19.9+j*.32,-19.8+j*.32)
    if i==0:
        for j in range(6):
            yield 'approach',block(-1.72,1.72,0,1-j/6,-24.36-j*.36,-24-j*.36)
    # Four metres between interleaved decks. Edge posts stop at each saddle.
    for t in (-.83,.83):
        for r in (19.62,24.38):
            foot = 0
            if i>=16:
                # Previous flight may have a flat station opposite this bay.
                prev = i-16
                foot = 1+8*(prev//32)+PITCH*max(0,prev%32-.5+t/2)-.46
            pier = strip(r-.17,r+.17,foot,y+rise*t/2-.8-foot,0,t-.065,t+.065)
            v = pier.vertices
            slope = np.where(v[:,1]>foot,rise,PITCH if i>=16 and i%32!=16 else 0)
            v[:,1] += slope*(-v[:,0]/(T*v[:,2])-t)/2
            yield 'pier',pier
        yield 'saddle',strip(19.4,24.6,y-.8,.34,rise,t-.07,t+.07)


def sanctuary(entry):
    for level in range(3):
        y = 1+8*level
        for j in range(48):
            yield 'board',sector(4,15.5,y-.2,y,j/24-1,(j+1)/24-1)
        for r,span in [(5,1.15),(14,4.2)]:
            yield from wedged_bent(span,-r,y,y+5.6)
            for x in (-span,span):
                yield from mitesaki(x,y+5.6,-r,-1)
            yield 'ring',sector(r-.27,r+.27,y+7.4,y+7.8)
        for s in (-1,1):
            a,b = sorted((s*.65,s*.73))
            if level:
                for start,end in [(4,4.73),(5.27,13.73),(14.27,15.5)]:
                    yield 'beam',sector(start,end,y-.6,y-.2,a,b)
        if level<2:
            if entry:
                continue
            yield 'plate',sector(15.6,16,y+7.4,y+7.8)
            yield from fan(15.6,18,y+7.15,.65,10,32,'kawara')
        else:
            yield 'hammer',sector(.9,15.8,y+7.8,y+8.3,-.25,.25)
            for r in (1,4,8,12,15.8):
                h = y+8.3+10*((19-r)/18)**2
                yield 'prop',sector(r-.1,r+.1,y+8.3,h-.24,-.18,.18)
                yield 'plate',sector(r-.16,r+.16,h-.24,h)
            yield from fan(1,19,y+8.3,10,20,40,'kawara')
        r,h = (19,y+8.3) if level==2 else (18,y+7.15)
        yield 'fascia',sector(r,r+.1,h-.15,h+.34)


def members():
    yield 'terrace',drum(27,-1,0)
    yield 'dais',drum(4,0,1)
    # Central votive lantern suspended through the three open galleries.
    yield 'chain',drum(.16,22,24.8)
    for j in range(3):
        y = 4+6*j
        yield 'gilt',drum(2.8,y,y+.28)
        yield 'paper',drum(2.4,y+.28,y+5.72)
        yield 'gilt',drum(2.8,y+5.72,y+6)
        for k in range(8):
            for x in (-.92,-.46,0,.46,.92):
                yield from turn([('lath',block(x-.04,x+.04,y+.28,y+5.72,-2.49,-2.4))],k*pi/4)
    yield 'crown',drum(1,24.8,25.3)
    yield 'spire',drum(1,35.3,36)
    yield 'mast',drum(.21,36,43)
    for i in range(9):
        yield 'gilt',drum(1.55-.12*i,36.5+.6*i,36.68+.6*i)
    for i in range(8):
        yield from turn(sanctuary(i%4==0),i*pi/4)
        yield from turn([('foundation',sector(4,15.5,0,.8))],i*pi/4)
    for side in (0,pi):
        for i in range(65):
            yield from turn(flight(i),side-i*pi/16)
