"""Peregrinus — a rising street of mercy beyond Vesper's lower gate."""
from math import pi
import numpy as np
from .abbey_tower import site as tower
from .historic import hull
from .ribvault import web_courses
from .stone_routes import blocked


def site(c):
    x,z = tower(c)
    return x,z-67


def grade(t):
    return max(0,min(t,54)-3)*7.2/51 + .15*(min(12,max(0,t-60))+min(12,max(0,t-78)))


def hospice(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    base = c.b-2.52+.9
    gold = 'pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,base+y+h/2,z-t),(w,h,d),peregrinus=tag)

    def slope(tag,u,t,w,d,y,end,thick,role):
        if w>3:
            for a in (-1,1):
                slope(tag,u+a*w/4,t,w/2,d,y,end,thick,role)
            return
        mesh = hull([(x+u+a*w/2,base+h+b*thick,z-t-i*d)
                     for i,h in enumerate((y,end)) for a in (-1,1) for b in (-1,0)])
        c.mesh(role,mesh,peregrinus=tag)

    # The common way divides at grade: bread below, shelter above.
    for i in range(5):
        bed('step',0,.15+.3*i,-.9,3.6,.3,.18*(i+1),'approach_step')
    bed('court',2,2.75,-.9,8,2.5,.9)
    bed('way',3,29,-.9,4,50,.9)
    bed('flags',0,81,-.9,12,54,.9)
    for t in range(108):
        slope('ramp',8,t,4,1,grade(t),grade(t+1),.36,'cloister_floor')
        for u in (6.2,9.8):
            slope('hood',u,t,.6,1,4+grade(t),4+grade(t+1),.34,gold)
            if u>8 or t not in (0,1,2,*range(54,60),*range(72,78),*range(90,96)):
                slope('rail',u,t,.32,1,1+grade(t),1+grade(t+1),1,'cloister_pier')
        slope('cover',8,t,4.6,1,4.3+grade(t),4.3+grade(t+1),.3,'cloister_web')
    for t in range(0,109,6):
        for u in (6.2,9.8):
            bed('post',u,t,-.9,.74,.74,4.9+grade(t))
            if t<108:
                c.arch('nave_arcade',x+u,base+grade(t),z-t-3,6,4,.42,.28,pi/2)
        if t<108:
            # Corbel tables carry the inclined flags between trestles.
            for j in range(6):
                slope('bearer',8,t+j,3.9,1,grade(t+j)-.36,grade(t+j+1)-.36,.52,'cloister_spur')

    arc = pointed_arc(3,3.45,10)
    for k in range(3):
        start = 54+18*k
        deck = grade(start)
        spring = deck-4.2
        for j in range(3):
            t = start+6*j+3
            for s in (-1,1):
                u = 3*s
                profile = [(1+p/3,base+spring+h) for p,h in arc[:11]]
                for course,m in web_courses(profile,3,z-t-3,z-t+3,.24):
                    c.mesh('cloister_web',m.apply_translation((x+u,0,0)),construction='ashlar stack',
                           unit='web',course=course,peregrinus='shell')
                for a in (-1,1):
                    c.rib('cloister_rib',[(x+u+p,base+spring+h,z-t+a*p) for p,h in arc],.18,
                          peregrinus=('rib',u,t,a))
                bed('boss',u,t,deck-1,.68,.68,.5,'vault_boss')
                bed('deck',u,t,deck-.52,6,6,.52,'cloister_floor')
                c.arch('nave_arcade',x+6*s,base,z-t,6,deck-.52,.58,.36,pi/2)
                c.arch('nave_arcade',x+6*s,base+deck,z-t,6,5.4,.58,.36,pi/2,cusped=True)
                # A pair of couches faces the aisle in each sleeping bay.
                if s<0 or j:
                    for a in (-1,1):
                        bed('cot',4*s,t+a*1.65,deck,2.3,1.1,.46)
                        c.add('cloister_floor',(x+4*s,base+deck+.55,z-t-a*1.65),(2.2,.18,1.04),peregrinus='quilt')
                        c.placements[-1].material = (152,48+30*k,55,255)
                        bed('pillow',4.8*s,t+a*1.65,deck+.64,.52,.86,.18,gold)
                bed('cornice',6*s,t,deck+5.4,.75,6,.38,gold)
                for n in range(6):
                    for q in range(4):
                        roof = hull([(x+s*(n+i),base+deck+10-.72*(n+i)+b,z-t+3-1.5*(q+r))
                                     for i in (0,1) for b in (0,.28) for r in (0,1)])
                        c.mesh('cloister_web',roof,peregrinus='roof')
            # Long stone distribution tables leave both through aisles open.
            for a in (-1,1):
                bed('leg',0,t+a*1.4,0,.72,.52,.82)
            bed('bread',0,t,.82,1.6,4,.22,gold)
            for u in (-6,0,6):
                bed('shaft',u,t-3,0,.86,.86,spring)
                bed('capital',u,t-3,spring-.34,1.15,1.15,.34,gold)
            for s in (-1,1):
                bed('jamb',6*s,t-3,deck,.86,.86,5.4)
                c.spire(x+6*s,base+deck+5.78,z-t+3,1.18,4,'pinnacle')
        # Three-sided oratory behind the western bedside arcade.
        t = start+9
        bed('chapel',-9,t,0,6,6,deck)
        bed('altar',-10.5,t,deck,1.1,3,1.1,gold)
        for a in (-1,1):
            bed('buttress',-12,t+a*3,0,1,1,deck+6)
            c.spire(x-12,base+deck+6,z-t-a*3,1.35,5,'pinnacle')
        for u,v,angle in ((-12,t,pi/2),(-9,t-3,0),(-9,t+3,0)):
            for a in (-2,0,2):
                c.arch('nave_arcade',x+u+(0 if angle else a),base+deck,z-v+(a if angle else 0),
                       2,5.5,.45,.22,angle,cusped=True)
            bed('sill',u,v,deck,.5 if angle else 6,6 if angle else .5,1)
            bed('lintel',u,v,deck+5.5,.68 if angle else 6,6 if angle else .68,.5,gold)
        c.spire(x-9,base+deck+6,z-t,6.4,10)
        for end in (start,start+18):
            bed('screen',0,end,deck,12,.52,5.78)
            for n in range(6):
                bed('gable',0,end,deck+5.78+.72*n,11-2*n,.52,.72)
    for u in (-6,0,6):
        bed('end',u,108,0,.86,.86,deck-.52)


def routes():
    for i in range(5):
        yield 0,-.15-.3*i,.18*(i+1)-.9
    for t in np.arange(.25,108,.5):
        yield 8,-t,grade(t)
    for u in np.arange(0,8,.25):
        yield u,-2,0
    for t in np.arange(2,108,.5):
        yield 3,-t,0
    for start in (54,72,90):
        for u in np.arange(0,8,.25):
            yield u,-start-3,grade(start)
        for t in np.arange(3,17,.25):
            yield 0,-start-t,grade(start)
        for u in np.arange(-9,0,.25):
            yield u,-start-9,grade(start)


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-2.52,z]
    points = routes() if samples is None else samples
    yield from blocked(local,((u,v,h+.9) for u,v,h in points))
