"""Folio — a high street for finished books above paired falls of drying yards."""
from math import pi, sin, cos
import numpy as np
from .peregrinus import site, faults as check
from .ribvault import web_courses


def faults(c,tri,samples=None):
    return check(c,tri,routes() if samples is None else samples)


def bindery(c):
    from .cathedral import pointed_arc
    x,z = site(c)
    base = c.b-1.62
    gold, floor = 'pier_capital','cloister_floor'

    def stone(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,base+y+h/2,z-t),(w,h,d),bindery=tag)

    def panel(tag,u,t,y,w,d,h,color):
        c.add(floor,(x+u,base+y+h/2,z-t),(w,h,d),bindery=tag)
        c.placements[-1].material = (*color,255)

    def press(u,t):
        stone('bed',u,t,9,3,1.6,1)
        for sign in (-1,1):
            stone('cheek',u+sign*1.25,t,10,.44,.65,2.6,gold)
        stone('head',u,t,12.6,3.1,.8,.5)
        for i in range(6):
            panel('folio',u,t,10+i*.1,1.65,1.18,.1,(158,43,34) if i in (0,5) else (248,212,137))
        stone('platen',u,t,10.6,2,1.4,.35,gold)
        stone('spindle',u,t,10.95,.32,.32,3.15)
        helix = [(x+u+.23*cos(i*pi/6),base+11+i*.04,z-t+.23*sin(i*pi/6)) for i in range(40)]
        c.rib('cloister_rib',helix,.065,bindery='thread')
        stone('bar',u,t,13.6,2.6,.18,.18,gold)

    for i in range(45):
        stone('rise',0,.2+.4*i,-.9,4,.4,.22*(i+1),'approach_step')
    for s in (-1,1):
        for i in range(45):
            stone('chevron',2.3*s,.2+.4*i,-.9,.6,.4,1+.22*(i+1))
        for j in range(7):
            t = 36+j*6
            stone('pier',s*1.85,t,-.9,.9,1.2,9.3)
            stone('column',s*1.85,t,9,.53,.6,4.5)
            if j<6:
                for y,h in ((-.9,9.3),(9,4.5)):
                    c.arch('nave_arcade',x+s*1.85,base+y,z-t-3,6,h,.55,.37,pi/2,cusped=y>0)
                stone('guard',s*1.85,t+3,9,.44,6,1)
                if s>0:
                    stone('crossing',0,t+3,8.4,4.5,6,.6,floor)
                    stone('canopy',0,t+3,13.5,4.8,6,.4,'cloister_web')
                    c.spire(x,base+13.9,z-t-3,4.8,5)
        for k in range(3):
            top,y = 72-12*k,6-3*k
            for i in range(15):
                stone('descent',6*s,top-.2-.4*i,-.9,4,.4,y+3.7-.2*i,'approach_step')
            for edge in (3.7,8.3):
                for j in range(6):
                    stone('coping',edge*s,top-.5-j,-.9,.6,1,y+4.9-.5*j)
            stone('yard',11*s,top-9,-.9,14,6,y+.9,floor)
            stone('wing',13.3*s,top-3,-.9,9.4,6,y+.9,floor)
            for edge in (8.9,17.7):
                for j in range(4):
                    v = top-4*j
                    stone('standard',edge*s,v,y,.56,.56,4)
                    if j<3 and (edge>9 or j==0):
                        c.arch('nave_arcade',x+edge*s,base+y,z-v+2,4,4,.46,.28,pi/2)
                stone('cornice',edge*s,top-6,y+4,.75,12,.32,gold)
            for j in range(4):
                v = top-1.5-3*j
                for a in (-1,1):
                    stone('rack',s*13.3+a*2.9,v,y,.21,.24,3.3)
                    stone('rail',s*13.3,v,y+1.65+a*1.45,6,.2,.2,gold)
                    panel('skin',s*13.3+a*1.4,v,y+.4,2.38,.12,2.7,(233,187+6*j,122))
    arc = pointed_arc(3,3.3,10)
    for start,end,tag in ((18,36,'scriptorium'),(72,96,'hall')):
        stone('podium',0,(start+end)/2,-.9,19,end-start,9.5)
        stone(tag,0,(start+end)/2,8.6,19,end-start,.4,floor)
        for t in range(start,end+1,6):
            for u in (-9,-3,3,9):
                stone('shaft',u,t,9,.84,.84,5.6)
                stone('cap',u,t,14.6,1.16,1.16,.4,gold)
                if abs(u)==9:
                    stone('spur',u*1.13,t,-.9,1.5,1.3,19.9,'cloister_spur')
                    c.spire(x+u*1.13,base+19,z-t,1.8,6,'pinnacle')
            if t in (start,end):
                for u in (-6,0,6):
                    c.arch('nave_arcade',x+u,base+9,z-t,6,9.54,.63,.44,cusped=True)
        for t in range(start+3,end,6):
            for u in (-6,0,6):
                profile = [(1+p/3,base+15+h) for p,h in arc[:11]]
                for course,m in web_courses(profile,3,z-t-3,z-t+3,.24):
                    c.mesh('cloister_web',m.apply_translation((x+u,0,0)),construction='ashlar stack',
                           unit='web',course=course,bindery='web')
                for a in (-1,1):
                    c.rib('cloister_rib',[(x+u+p,base+15+h,z-t+a*p) for p,h in arc],.18,
                          bindery=('rib',u,t,a))
                stone('boss',u,t,17.92,.72,.72,.62,'vault_boss')
                stone('roof',u,t,18.54,6,6,.46,floor)
                c.spire(x+u,base+19,z-t,6,7 if u else 15)
                if u:
                    c.arch('nave_arcade',x+1.5*u,base+9,z-t,6,9.54,.72,.46,pi/2)
                    if start==72:
                        press(u,t)
                    else:
                        stone('desk',u,t,9,1.6,4,1,gold)
                        for i in range(3):
                            panel('leaf',u,t+1.3*(i-1),10,1.2,1,.1,(248,218,163))


def routes():
    for i in range(45):
        yield 0,-.2-.4*i,.22*(i+1)-.9
    for t in np.arange(18.25,96,.5):
        yield 0,-t,9
    for s in (-1,1):
        for u in np.arange(.25,6.25,.25):
            yield s*u,-73.25,9
        for t in (72.25,72.75):
            yield s*6,-t,9
        for k in range(3):
            top,y = 72-12*k,6-3*k
            for i in range(15):
                yield 6*s,-top+.2+.4*i,y+2.8-.2*i
            for i in range(12):
                yield 6*s,-top+6.25+.5*i,y
            for u in np.arange(6,17.5,.5):
                yield u*s,-top+9,y
