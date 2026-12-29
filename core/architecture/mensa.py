"""Mensa — a single-span dining nave rising above three salt aisles."""
from math import pi, sin, cos, tau
import numpy as np
from .peregrinus import site, faults as check
from .ribvault import web_courses


def faults(c,tri,samples=None):
    return check(c,tri,routes() if samples is None else samples)


def mensa(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    base = c.b-1.62
    floor,cap = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,base+y+h/2,z-t),(w,h,d),mensa=tag)

    def panel(tag,u,t,y,w,d,h,color):
        c.add(floor,(x+u,base+y+h/2,z-t),(w,h,d),mensa=tag)
        c.placements[-1].material = (*color,255)

    def vault(u,t,y,r,rise):
        arc = pointed_arc(r,rise,12)
        profile = [(1+p/r,base+y+h) for p,h in arc[:13]]
        for course,m in web_courses(profile,r,z-t-3,z-t+3,.24):
            c.mesh('cloister_web',m.apply_translation((x+u,0,0)),construction='ashlar stack',
                   unit='web',course=course,mensa='web')
        for a in (-1,1):
            c.rib('cloister_rib',[(x+u+p,base+y+h,z-t+a*p*3/r) for p,h in arc],.24 if r>3 else .16,
                  mensa=('rib',u,t,y,a))
        bed('boss',u,t,y+rise-.42,.9,.9,.66,'vault_boss')

    for i in range(5):
        bed('lower',0,.2+.4*i,-.9,4,.4,.18*(i+1),'approach_step')
    bed('court',0,4,-.9,18,4,.9,floor)
    for i in range(45):
        bed('rise',0,6.2+.4*i,-.9,5,.4,1.1+.2*i,'approach_step')
        for s in (-1,1):
            bed('rail',s*2.8,6.2+.4*i,-.9,.6,.4,2.1+.2*i)
    for s in (-1,1):
        bed('salt_way',s*6,15,-.9,6,18,.9,floor)
        for t in (6,12,18):
            c.arch('nave_arcade',x+s*8.65,base,z-t-3,6,5,.68,.45,pi/2)
            bed('cover',s*6,t+3,5,6,6,.42,'cloister_web')
            bed('post',s*3.4,t,0,.7,.7,5)
    bed('cellar',0,48,-.9,19,48,.9,floor)
    bed('hall',0,48,8.54,19,48,.46,floor)
    # Buttressed cliff toes leave the salt aisle open behind them.
    for j in range(8):
        for s in (-1,1):
            for k in range(5):
                w = 2.6+.6*(4-k)+.55*(j%3)
                bed('scarp',s*(9.5+w/2),27+6*j,-.9+1.8*k,w,5,1.8,'cloister_spur')
    for t in range(24,73,6):
        for u in (-9,-3,3,9):
            bed('spring',u,t,0,.88,.88,4.5)
            bed('impost',u,t,4.5,1.18,1.18,.5,cap)
            if abs(u)==9:
                bed('respond',u,t,5,.92,.92,13)
                for k in range(4):
                    bed('spur',u*1.16,t,5*k,2.9-.45*k,1.5,5,'cloister_spur')
                c.spire(x+u*1.16,base+20,z-t,1.65,7,'pinnacle')
        if t in (24,72):
            for u in (-6,0,6):
                c.arch('nave_arcade',x+u,base,z-t,6,8.54,.7,.52)
                c.arch('nave_arcade',x+u,base+9,z-t,6,9,.7,.5,cusped=True)
            c.rose(x,base+21.6,z-t,3.5)
            bed('beam',0,t,17.6,18,.75,.4,cap)
    for t in range(27,72,6):
        vault(0,t,18,9,8)
        for u in (-6,0,6):
            vault(u,t,5,3,3.3)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*9,base,z-t,6,8.54,.75,.55,pi/2)
            c.arch('nave_arcade',x+s*9,base+9,z-t,6,9,.75,.45,pi/2,cusped=True)
            for a in (-1,1):
                c.arch('nave_arcade',x+s*9,base+10,z-t+1.35*a,2.7,5.5,.35,.24,pi/2)
            bed('sill',s*9,t,9,.72,6,1)
            bed('ledge',s*9,t,17.6,1,6,.4,cap)
            bed('bin',s*7.7,t,0,1.7,4,1)
            for k in range(4):
                panel('salt',s*7.7,t,1+.18*k,1.5-.3*k,2.8-.6*k,.18,(229,223,198))
            if s<0 or t not in (33,39,45,51):
                for a in (-1,1):
                    bed('trestle',s*5,t+a*1.6,9,1,.35,.84)
                    bed('bench',s*5+a*1.36,t,9,.52,5,.51,cap)
                bed('mensa',s*5,t,9.84,1.65,5,.16,cap)
                for i in range(4):
                    for a in (-1,1):
                        panel('trencher',s*5+a*.44,t+(i-1.5)*1.2,10,.55,.74,.09,(165,80,39))

    # The canopy floor doubles as a reader's balcony. Leave the west arcade open.
    for i in range(20):
        bed('reader',6,35.2+.4*i,9,2.4,.4,.2*(i+1),'approach_step')
        bed('string',7.4,35.2+.4*i,9,.4,.4,1+.2*(i+1))
    bed('balcony',6,45.5,12.6,5,5,.4,floor)
    for s in (-1,1):
        c.arch('nave_arcade',x+6,base+9,z-45.5+s*2.2,4.4,3.6,.52,.35,cusped=True)
        c.arch('nave_arcade',x+6+s*2.2,base+9,z-45.5,4.4,3.6,.52,.35,pi/2,cusped=True)
        bed('parapet',6+2.2*s,45.5,13,.4,5,1,cap)
        bed('stanchion',6+2.2*s,47.7,13,.52,.52,4.5)
    bed('desk',4.48,45.5,13,.7,1.7,1.16)
    for s in (-1,1):
        panel('page',4.48,45.5+s*.36,14.16,.68,.7,.08,(248,221,157))
    bed('back',6,47.7,13,4.4,.4,1)
    c.arch('nave_arcade',x+6,base+13,z-47.7,4.4,4.5,.52,.28,cusped=True)
    bed('crown',6,47.7,17.5,5,1.8,.38,cap)
    c.spire(x+6,base+17.88,z-47.7,2.8,5)
    bed('bowl',6,45.5,9,2.4,2.4,.78)
    panel('pool',6,45.5,9.78,2.28,2.28,.08,(45,139,152))
    bed('fountain',6,45.5,9.86,.4,.4,1.6,cap)
    for i in range(8):
        a = tau*i/8
        jet = [(x+6+q*cos(a),base+11.3-1.44*q*q,z-45.5+q*sin(a)) for q in np.linspace(0,1,9)]
        start = len(c.placements)
        c.rib('cloister_rib',jet,.045,mensa='jet')
        for p in c.placements[start:]:
            p.material = (68,175,195,255)


def routes():
    for i in range(5):
        yield 0,-.2-.4*i,-.9+.18*(i+1)
    for t in np.arange(2.25,6,.5):
        yield 0,-t,0
    for s in (-1,1):
        for u in np.arange(.25,6.25,.25):
            yield u*s,-4,0
        for t in np.arange(4.25,72,.5):
            yield 6*s,-t,0
        for u in np.arange(0,6,.25):
            yield u*s,-27,0
    for i in range(45):
        yield 0,-6.2-.4*i,.2*(i+1)
    for t in np.arange(24.25,72,.5):
        yield 0,-t,9
        yield 0,-t,0
    for u in np.arange(.25,6.25,.25):
        yield u,-34,9
    for i in range(20):
        yield 6,-35.2-.4*i,9+.2*(i+1)
    for t in np.arange(43.25,47,.5):
        yield 6,-t,13
    for u in np.arange(.25,4.75,.25):
        yield u,-45.5,9
