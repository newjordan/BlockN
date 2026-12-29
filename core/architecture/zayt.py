"""Dar al-Zayt — edge-runner mills and the sixteen-sided oil bourse."""
from collections import Counter
from math import cos, sin, tau, tan
from .albolafia import JADE, OCHRE, RISE
from .dyeworks import X, inlet, basins, cascade
from .historic import sector_mesh
from .watercourt import origin
from .waraq import faults as check

GOLD = (242,180,58,255)
CLAY = (167,65,39,255)
PALE = (231,205,158,255)


def compose(m):
    f,z = m.y_f+RISE,origin(m)

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def belt(tag,u,v,y,h,r,R,n,color,shift=0,phase=0):
        for j in range(n):
            a = tau*(j+phase)/n
            mesh = sector_mesh(0,0,r,R,a,a+tau/n,y,y+h,r+shift,R+shift)
            mesh.apply_translation([X+u,f,z+v])
            m.mesh('gallery_arch',mesh,part=tag,oil=True)
            m.placements[-1].material = color

    lay('oil_quay',X+21,-.45,23,52,.45,40)
    for j in range(20):
        lay('crib',X+21,-6.48,4+2*j,52,6.03,.8)
    inlet(m,z,f,lay,'zayt.feed')
    basins(lay)
    # Two stone barrels spanning a double horseshoe colonnade.
    for u in (6,12,18):
        for j in range(6):
            v = 10+6*j
            for y,h,w,c in [(0,.5,1.35,JADE),(.5,2.5,.86,None),(3,.4,1.36,GOLD),
                            (3.4,3.4,.86,None),(6.8,.4,1.36,OCHRE),(7.2,3,.86,None)]:
                lay('mill_post',X+u,y,v,w,h,w,c)
            if j:
                for k in range(2):
                    m.ring('gallery_arch','z',z+v-3,X+u,2.48,f+3.4+k*3.8,.52,
                           f'zayt.post.{u}.{j}.{k}',.8 if not k else 0,.86,'oil')
        lay('cornice',X+u,10.2,25,1.1,.5,31,GOLD)
    for u in (9,15):
        for j in range(62):
            m.ring('gallery_arch','x',X+u,z+9.75+.5*j,2.5,f+10.7,.5,
                   f'zayt.vault.{u}.{j}',0,.5,'oil')
        for v in range(13,40,6):
            belt('bed',u,v,0,.54,.12,1.86,32,PALE)
            belt('rim',u,v,.54,.34,1.65,1.86,32,JADE)
            lay('pivot',X+u,0,v,.24,2.9,.24,CLAY)
            lay('oil_axle',X+u,1.3,v,2.74,.2,.2,GOLD)
            for s in (-1,1):
                for j in range(28):
                    a = tau*j/28
                    mesh = sector_mesh(0,0,.14,.86,a,a+tau/28,s*.95-.28,s*.95+.28)
                    mesh.vertices[:] = mesh.vertices[:,[1,0,2]]
                    mesh.invert()
                    mesh.apply_translation([X+u,f+1.4,z+v])
                    m.mesh('gallery_arch',mesh,part='runner',oil=True)
                    m.placements[-1].material = OCHRE if j%4 else CLAY

    def jar(u,v,y):
        for k,(a,b) in enumerate(zip((.08,.28,.32,.13,.13),(.28,.32,.13,.13,.18))):
            belt('amphora',u,v,y+k*.23,.23,a-.04,a,10,CLAY if k!=2 else GOLD,b-a)

    # Tangential arches bearing a ribbed dome. Four clear axial entrances.
    half = 10*tan(tau/32)
    for j in range(16):
        start = len(m.placements)
        lay('bourse_pier',X+33+half,0,14,1,5,1.2)
        lay('abacus',X+33+half,5,14,1,.4,1,GOLD)
        m.ring('gallery_arch','x',X+33,z+14,1.5,f+5.4,half-1.5,f'zayt.souk.{j}',.52,1,'oil')
        for side in (-1,1):
            lay('frieze',X+33+side*half/2,5.92+half,14,half,.6,1,JADE)
        if j%4:
            lay('stall',X+33,0,17,2.5,.9,1,JADE)
            for t in (-.8,0,.8):
                jar(33+t,17,.9)
        m.turn_by(start,tau*j/16,X+33,z+24)
    base = 6.52+half
    for k in range(6):
        belt('drum',33,24,base+.36*k,.36,9.48,10.58,96,GOLD if k%3==0 else PALE,phase=.5*(k%2))
    for k in range(32):
        a,b = 1.51*k/32,1.51*(k+1)/32
        r,R = 9.6*cos(a),9.6*cos(b)
        for j in range(96):
            w = 1 if j%6==0 else .62
            mesh = sector_mesh(X+33,z+24,r,r+w,tau*j/96,tau*(j+1)/96,
                               f+base+2.16+11*sin(a),f+base+2.16+11*sin(b),R,R+w)
            m.mesh('gallery_arch',mesh,part='cupola',oil=True)
            m.placements[-1].material = GOLD if not j%6 else JADE if k%8 else PALE
    belt('crown',33,24,base+2.16+11*sin(1.51),.74,.56,1.28,32,GOLD)

    for s in (-1,1):
        u = 33+5*s
        lay('watch',X+u,0,40,5,11,5)
        for k in range(4):
            lay('string',X+u,11+.32*k,40,5+.3*k,.32,5+.3*k,JADE if k%2 else GOLD)
        for a in range(-2,3):
            for b in range(-2,3):
                if max(abs(a),abs(b))==2 and not (a+b)%2:
                    lay('merlon',X+u+a*1.26,12.28,40+b*1.26,.82,1.2,.82)
    m.ring('gallery_arch','x',X+33,z+40,2.5,f+5,.6,'zayt.port',.8,1,'oil')
    lay('wharf',X+31,-6.48,42.7,32,6.03,.6)
    lay('harbour',X+33,-1.4,52,36,.3,18,JADE)
    lay('ferry',X+33,-.72,49,5,.72,12,OCHRE)
    for s in (-1,1):
        lay('gunwale',X+33+s*2.4,0,49,.2,.62,12,CLAY)
        for j in range(13):
            for u in (1,1.86):
                jar(33+s*u,44+j*.82,0)


def intact(members):
    counts = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            counts[t['opening_id']] += 1
        if t.get('oil'):
            counts[t['part']] += 1
    keys = ['zayt.feed','zayt.port']+[f'zayt.souk.{j}' for j in range(16)]
    keys += [f'zayt.post.{u}.{j}.{k}' for u in (6,12,18) for j in range(1,6) for k in range(2)]
    keys += [f'zayt.vault.{u}.{j}' for u in (9,15) for j in range(62)]
    return all(counts[key]==1 for key in keys) and all(counts[tag]==n for tag,n in
        [('cupola',3072),('crown',32),('drum',576),('bed',320),('rim',320),('runner',560),('amphora',4400)])


def lanes():
    for a,b,c,d in [(-4,-3,3,42),(-4,34,5.5,6.5),(-4,22,41,42),(4,5,6,42),
                    (20,21,6,42),(20,46,23.5,24.5),(32.5,33.5,6,55)]:
        yield a,b,0,c,d,2.1
    for u in (6,12,18):
        for v in range(13,40,6):
            yield u-.48,u+.48,0,v-2.25,v+2.25,2.1
    for v in range(16,39,6):
        for u in (9,15):
            yield u-2.2,u+2.2,0,v-.45,v+.45,2.1
    for a,b,y,r in cascade():
        yield .02-r,r-.02,y,a,b,.2


def faults(m,boxes):
    return check(m,boxes,lanes)
