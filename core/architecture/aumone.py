"""Sainte-Aumône: cliff wards descending from the cloister to the bread hall."""
from math import pi
from .cathedral import pointed_arc
from .hortus import arcade, site
from .ribvault import web_courses
from .stone_routes import blocked


def aumone(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'
    oak,linen,madder,blue = (124,66,39),(250,227,182),(161,48,41),(33,111,135)

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),aumone=tag)

    def part(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),aumone=tag)
        c.placements[-1].material = (*color,255)

    def cot(u,t,y,color):
        for s in (-1,1):
            for a in (-1,1):
                part('foot',u+s*.53,t+a*1.1,y,.14,.14,1.15,oak)
            part('pole',u+s*.53,t,y+.39,.14,3.36,.15,oak)
        part('pallet',u,t,y+.42,.94,2.2,.19,linen)
        part('quilt',u,t+.32,y+.61,.96,1.53,.12,color)
        part('stripe',u,t+.82,y+.73,.96,.13,.04,linen)
        part('pillow',u,t-.79,y+.61,.82,.48,.21,linen)

    bay = arcade(c,x,z,bed,'aumone')
    for t in range(3,24,6):
        bed('bridge',0,t,-.6,6,6,.6,floor)
        bay(0,t,0)
        cot(-1.42,t,0,madder)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*2.65,c.b-12,z-t,6,11.4,.7,.55,pi/2)
            bed('sill',s*2.65,t,0,.7,6,1,cap)
            bed('pier',s*2.65,t-2.55,-12,1,.9,11.4)
    for level,t in enumerate((27,45,63)):
        y = -3*level
        bed('landing',0,t,-12,6,6,12+y,floor)
        bay(0,t,y)
        for i in range(15):
            bed('step',0,t+3.2+.4*i,-12,6,.4,11.8+y-.2*i,'approach_step')
        if level < 2:
            bed('apron',0,t+12,-12,6,6,9+y,floor)
        for s in (-1,1):
            bed('ward',12*s,t+3,-12,18,12,12+y,floor)
            for u in (6*s,12*s,18*s):
                bay(u,t,y)
                bay(u,t+6,y)
                for a in (-1,1):
                    cot(u+1.6*a,t+6,y,blue if a==s else madder)
                # Paired lancets and a battered outer spur below each ward end.
                for a in (-1,1):
                    c.arch('cloister_portal',x+u+a*1.26,c.b+y,z-t-9,2.52,5,.4,.21,cusped=True)
                for j in range(3):
                    bed('spur',u+2.58*s,t+9.5+j,-12,.84,1,15+y-2*j)
            if level < 2:
                bed('guard',s*2.72,t+12,y-3,.56,6,1,cap)

    # Double-scale quadripartite vaults share the arch at the central responds.
    bed('hall',0,84,-12,14,24,3,floor)
    arc = pointed_arc(6,8,16)
    profile = [(1+p/6,c.b-1+q) for p,q in arc[:17]]
    for t in (72,84,96):
        c.arch('nave_arcade',x,c.b-9,z-t,12,16,1,.67)
        for s in (-1,1):
            bed('respond',6*s,t,-9,1.5,1.5,7.4)
            bed('impost',6*s,t,-1.6,1.94,1.94,.6,cap)
            for j in range(4):
                bed('buttress',s*(7.25+j),t,-12,1,1.32,16-3*j)
            c.spire(x+s*7.25,c.b+4,z-t,1.36,5)
    for t in (78,90):
        for k,m in web_courses(profile,6,z-t-6,z-t+6,.36):
            c.mesh('cloister_web',m.apply_translation((x,0,0)),aumone='shell',
                   construction='ashlar stack',course=k,unit='web')
        bed('key',0,t,6.42,1,1,1,'vault_boss')
        for s in (-1,1):
            # Stop each half-rib at the boss; no diagonal courses across the key.
            for half in (arc[:17],arc[16:]):
                c.rib('cloister_rib',[(x+p,c.b-1+q,z-t+s*p) for p,q in half],.28,
                      aumone=('great_rib',t,s))
            c.arch('nave_arcade',x+s*6,c.b-9,z-t,12,16,1,.67,pi/2)
            for a in (-3,3):
                for y in (-9,-1):
                    c.arch('nave_arcade',x+s*6,c.b+y,z-t-a,6,8,.6,.42,pi/2,cusped=True)
                bed('string',6*s,t+a,-1.4,.9,6,.4,cap)
                if a == -3:
                    bed('mullion',6*s,t,-9,.76,.76,8)
                bed('counter',3.6*s,t+a,-8.1,1.6,5.4,.23,cap)
                for b in (-2,2):
                    bed('trestle',3.6*s,t+a+b,-9,1.32,.48,.9)
                for j in range(7):
                    for b in (-1,1):
                        part('loaf',3.6*s+.36*b,t+a+.72*(j-3),-7.87,.51,.56,.27,(216,141,57))


def routes():
    for i in range(75):
        yield 0,-.2-.4*i,0
    for level,t in enumerate((27,45,63)):
        y = -3*level
        for i in range(15):
            yield 0,-t-3.2-.4*i,y-.2*(i+1)
        for i in range(30):
            yield 0,-t-9.2-.4*i,y-3
        for i in range(-40,41):
            yield i/2,-t,y
        for u in (-18,-12,-6,6,12,18):
            for i in range(1,17):
                yield u,-t-i/2,y
    for i in range(40):
        yield 0,-75.2-.5*i,-9


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))
