"""Salvia — three medicinal garths on a stepped limestone podium."""
from math import pi
import numpy as np
from .peregrinus import site, faults as check


def faults(c,tri,samples=None):
    return check(c,tri,routes() if samples is None else samples)
from .ribvault import web_courses


def gardens(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    base = c.b-1.62
    gold = 'pier_capital'
    floor = 'cloister_floor'

    def stone(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,base+y+h/2,z-t),(w,h,d),salvia=tag)

    def tile(tag,u,t,y,w,d,h,color):
        if d>2:
            for s in (-1,1):
                tile(tag,u,t+s*d/4,y,w,d/2,h,color)
            return
        c.add(floor,(x+u,base+y+h/2,z-t),(w,h,d),salvia=tag)
        c.placements[-1].material = (*color,255)

    for i in range(5):
        stone('entry',0,.2+.4*i,-.9,4,.4,.18*(i+1),'approach_step')
    for k in range(3):
        mid,y = 14+30*k,3*k
        stone('hill',0,mid,-.9,25,24,.6+y)
        stone('walk',0,mid,y-.3,25,24,.3,floor)
        for s in (-1,1):
            for i in range(-3,4):
                posts = [(12*s,4*i)]
                if 0<abs(i)<3:
                    posts.append((4*i,12*s))
                for u,v in posts:
                    stone('post',u,mid+v,y,.68,.68,4.5)
                    stone('cap',u,mid+v,y+4.5,.94,.94,.32,gold)
            # Four corner canopies and the sixteen-bay inner square share their imposts.
            for a in (-8,-4,0,4,8):
                stone('shaft',8*s,mid+a,y,.58,.58,4.82)
                if 0<abs(a)<8:
                    stone('shaft',a,mid+8*s,y,.58,.58,4.82)
            for r in (8,12):
                for a in range(2-r,r,4):
                    for u,v,angle in ((s*r,a,pi/2),(a,s*r,0)):
                        if not angle and a==-2:
                            continue
                        width = 8 if not angle and a==2 else 4
                        if width==8:
                            u = 0
                        c.arch('nave_arcade',x+u,base+y,z-mid-v,width,4.5,.44,.28,angle,cusped=True)
                        stone('string',u,mid+v,y+4.5,.62 if angle else width,4 if angle else .62,.32,gold)
            stone('hood',10*s,mid,y+4.82,4.8,24.8,.4,'cloister_web')
            stone('hood',0,mid+10*s,y+4.82,15.2,4.8,.4,'cloister_web')
            for a in (-1,1):
                c.spire(x+10*s,base+y+5.22,z-mid-10*a,5,6+k,'pinnacle')
                # Raised parterres: carved borders around contrasting medicinal crops.
                u,t = 4*s,mid+4*a
                stone('bed',u,t,y,5,5,.56)
                for j in range(7):
                    tile('herb',u+.61*(j-3),t,y+.56,.53,4.3,.24+.08*(j%3),
                         [(62,110,76),(131,150,68),(124,83,147)][(k+j//3)%3])
        if k<2:
            for i in range(15):
                stone('rise',0,mid+12.2+i*.4,-.9,4,.4,y+1.1+.2*i,'approach_step')
            for s in (-1,1):
                stone('parapet',2.3*s,mid+15,-.9,.6,6,y+4.6)

    # Split level at the last garth: two level bridges flank the votive descent.
    for i in range(30):
        stone('descent',0,86.2+i*.4,-.9,4,.4,6.7-.2*i,'approach_step')
    for s in (-1,1):
        for t in (89,95):
            stone('bridge',5*s,t,5.5,6,6,.5,floor)
            for u in (2.3,7.7):
                c.arch('nave_arcade',x+s*u,base-.9,z-t,6,6.4,.6,.52,pi/2)
                stone('rail',s*u,t,6,.55,6,.92)
    stone('chapel',0,110,-.9,19,24,.9,floor)
    arc = pointed_arc(3,3.3,10)
    for level,spring in ((0,2),(6,11)):
        for u in (-9,-3,3,9):
            for t in range(98,123,6):
                stone('respond',u,t,level,.88,.88,spring-level)
                stone('impost',u,t,spring-.4,1.2,1.2,.4,gold)
        for t in range(101,123,6):
            for u in (-6,0,6):
                profile = [(1+p/3,base+spring+h) for p,h in arc[:11]]
                for course,m in web_courses(profile,3,z-t-3,z-t+3,.24):
                    c.mesh('cloister_web',m.apply_translation((x+u,0,0)),construction='ashlar stack',
                           unit='web',course=course,salvia='shell')
                for a in (-1,1):
                    c.rib('cloister_rib',[(x+u+p,base+spring+h,z-t+a*p) for p,h in arc],.18,
                          salvia=('rib',level,u,t,a))
                stone('boss',u,t,spring+2.92,.7,.7,.62,'vault_boss')
                stone('deck' if not level else 'roof',u,t,spring+3.54,6,6,.46,floor)
                if u:
                    c.arch('nave_arcade',x+1.5*u,base+level,z-t,6,spring+3.54-level,.72,.45,pi/2)
                    if level:
                        stone('bench',u,t,6,1.6,4,1,gold)
                        for j in range(5):
                            tile('jar',u,t+.7*(j-2),7,.45,.45,.68,(37,117,127))
                            stone('lid',u,t+.7*(j-2),7.68,.52,.52,.12,gold)
        for t in (98,122):
            for u in (-6,0,6):
                c.arch('nave_arcade',x+u,base+level,z-t,6,spring+3.54-level,.65,.4,cusped=True)
    for s in (-1,1):
        for t in range(98,123,6):
            stone('spur',10*s,t,-.9,1.2,1.4,15.9,'cloister_spur')
            c.spire(x+10*s,base+15,z-t,1.8,7,'pinnacle')
    for t in range(101,123,6):
        for u in (-6,0,6):
            c.spire(x+u,base+15,z-t,6.4,13 if not u else 6)
    for s in (-1,1):
        stone('font',s*1.6,117,0,.4,6,.8,gold)
        stone('font',0,117+s*2.8,0,2.8,.4,.8,gold)
    tile('spring',0,117,0,2.8,5.2,.6,(39,148,176))
    stone('altar',0,121,0,3,1,1.2,gold)


def routes():
    for i in range(5):
        yield 0,-.2-.4*i,.18*(i+1)-.9
    for k in range(3):
        mid = 14+30*k
        for v in np.arange(-11.75,12,.5):
            yield 0,-mid-v,3*k
            for s in (-1,1):
                yield 10*s,-mid-v,3*k
                yield v,-mid-10*s,3*k
        if k<2:
            for i in range(15):
                yield 0,-mid-12.2-.4*i,3*k+.2*(i+1)
    for i in range(30):
        yield 0,-86.2-.4*i,5.8-.2*i
    for t in np.arange(98.25,114,.5):
        yield 0,-t,0
    for s in (-1,1):
        for t in np.arange(84.25,102,.5):
            yield 5*s,-t,6
        for u in np.arange(0,5,.25):
            yield s*u,-99.5,6
    for t in np.arange(99.5,122,.5):
        yield 0,-t,6
