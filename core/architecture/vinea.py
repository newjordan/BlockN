"""Vinea — the frater's tithe causeway and three descending vintage courts."""
from math import pi, tau
import numpy as np
from .abbey import entrance
from .historic import sector_mesh
from .ribvault import web_courses
from .stone_routes import blocked


def site(c):
    x,z = entrance(c)
    return x,z-19.2


def vinea(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    floor, trim = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),vinea=tag)

    def piece(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),vinea=tag)
        c.placements[-1].material = (*color,255)

    for j in range(5):
        t = 3+6*j
        bed('tithe',0,t,-.6,4,6,.6,floor)
        for s in (-1,1):
            u = s*1.7
            bed('pier',u,t-2.5,-12,1,1,11.4)
            c.arch('nave_arcade',x+u,c.b-12,z-t,6,11.4,.9,.48,pi/2)
            bed('rail',u,t,0,.5,6,1,trim)
    bed('abutment',0,29.5,-12,4,1,11.4)

    arc = pointed_arc(3,3.7,10)
    oak,iron = (149,76,37),(67,59,56)
    for k in range(3):
        t,y = 39+18*k,-3*(k+1)
        for i in range(15):
            bed('step',0,t-8.8+i*.4,-12,4,.4,14.8+y-i*.2,'approach_step')
        bed('landing',0,t+3,-12,4,12,12+y,floor)
        for s in (-1,1):
            # The upper vine bed backs the flight; the lower one opens off the arcade.
            for v,h in ((t-6,y+3),(t+6,y)):
                bed('terrace',11*s,v,-12,18,6,12+h)
                for a in (-1,1):
                    for j in range(9):
                        u = s*(3+2*j)
                        piece('stake',u,v+a,h,.13,.13,1.8,oak)
                        piece('cordon',u,v+a,h+1.31,2,.15,.14,oak)
                        for b in (-.6,0,.6):
                            piece('leaf',u+b,v+a,h+1.45,.58,.63,.37,(87+4*j,107+9*k,47))
                            for r in range(3):
                                w = .32-.08*r
                                piece('grape',u+b,v+a-.15,h+1.15-.15*r,w,w,.16,(102,50,77))
            bed('aisle',11*s,t,-12,18,6,12+y,floor)
            for j in range(4):
                u = s*(2+6*j)
                for a in (-1,1):
                    bed('shaft',u,t+3*a,y,.86,.86,4.6)
                    bed('cap',u,t+3*a,y+4.6,1.16,1.16,.4,trim)
                    if j<3:
                        c.arch('nave_arcade',x+u+3*s,c.b+y,z-t-3*a,6,8.7,.64,.4,cusped=True)
                    else:
                        c.spire(x+u,c.b+y+9.4,z-t-3*a,1.3,5,'pinnacle')
                c.arch('nave_arcade',x+u,c.b+y,z-t,6,8.7,.64,.4,pi/2)
            for j in range(3):
                u = s*(5+6*j)
                profile = [(1+p/3,c.b+y+5+q) for p,q in arc[:11]]
                for course,m in web_courses(profile,3,z-t-3,z-t+3,.28):
                    c.mesh('cloister_web',m.apply_translation((x+u,0,0)),vinea='web',
                           construction='ashlar stack',course=course,unit='web')
                for a in (-1,1):
                    c.rib('cloister_rib',[(x+u+p,c.b+y+5+q,z-t+a*p) for p,q in arc],.2,
                          vinea=('rib',u,t,a))
                bed('boss',u,t,y+8.3,.72,.72,.68,'vault_boss')
                bed('roof',u,t,y+8.98,6,6,.42,floor)
                c.spire(x+u,c.b+y+9.4,z-t,6,10 if j==1 else 6)

                # Opposing open fermenters and basket presses, leaving the south aisle clear.
                v = t-1.25
                bed('plinth',u,v,y,2.7,2.7,.42,trim)
                height = 1.2 if s<0 else 2.65
                for i in range(24):
                    for part,r,R,b,h,color in [('stave',1,1.12,0,height,oak),
                            ('foot',1.12,1.16,.15,.13,iron),('rim',1.12,1.16,height-.28,.13,iron)]:
                        low = c.b+y+.42+b
                        m = sector_mesh(x+u,z-v,r,R,tau*i/24,tau*(i+1)/24,low,low+h)
                        c.mesh('bell_beam',m,vinea=(part,u,t,i))
                        c.placements[-1].material = (*color,255)
                c.add('bell_beam', (x+u,c.b+y+.42+height-.23,z-v),(1.98,.18,1.98),
                      'CYLINDER',radius=.99,vinea='must' if s>0 else 'platen')
                c.placements[-1].material = (113,26,50,255) if s>0 else (*oak,255)
                if s<0:
                    for a in (-1,1):
                        piece('post',u+1.52*a,v,y,.34,.48,4.1,oak)
                    piece('yoke',u,v,y+4.1,3.7,.64,.47,oak)
                    piece('ram',u,v,y+1.48,.28,.28,3.72,iron)
                    piece('lever',u,v,y+4.86,3,.18,.18,oak)
                    for i in range(14):
                        piece('thread',u,v,y+1.64+.17*i,.42,.42,.07,iron)


def routes():
    for t in np.arange(.2,30,.4):
        yield 0,-t,0
    for k in range(3):
        t,y = 39+18*k,-3*(k+1)
        for i in range(15):
            yield 0,-t+8.8-.4*i,y+2.8-.2*i
        for v in np.arange(-2.8,9,.4):
            yield 0,-t-v,y
        for u in np.arange(-19,19.1,.5):
            yield u,-t-1.4,y


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))
