"""Sainte-Mélisse: two hospital naves sharing a scalloped sanctuary."""
from math import cos, sin, pi
from .fanvault import fan_courses
from .historic import sector_mesh
from .hortus import site
from .stone_routes import blocked


def melisse(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),melisse=tag)

    def piece(tag,u,t,y,w,d,h,color):
        if tag in ('loam','bush'):
            for k in (-1,1):
                for l in (-1,1):
                    piece('patch',u+k*w/4,t+l*d/4,y,w/2,d/2,h,color)
            return
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),melisse=tag)
        c.placements[-1].material = (*color,255)

    def place(role,m,**tags):
        m.apply_translation((x+s*3,0,z))
        c.mesh('cloister_rib' if role=='rib' else 'cloister_web',m,
               construction='ashlar stack',melisse=role,unit=role,
               course=tags.get('ring',12),cell=('melisse',s,tags['bay']),**tags)

    gold,water = (240,179,66),(70,166,177)
    for t in range(6,49,6):
        bed('trunk',0,t,-12,.84,.84,19.7)
        bed('spring',0,t,7.7,1.12,1.12,.4,cap)
    c.arch('nave_arcade',x,c.b,z,6,8,.7,.48)
    for s in (-1,1):
        fan_courses(place,3,list(range(-48,1,6)),6,2.88,2.4,7,c.b+10.5,split_heel=True)
        for u in (3,9):
            for t in range(3,48,6):
                bed('deck',s*u,t,-.6,6,6,.6,floor)
                bed('roof',s*u,t,10.68 if u==3 else 6,6,6,.46,cap)
                c.arch('nave_arcade',s*u+x,c.b-12,z-t+2.6,6,11.4,1,.6)
        for t in range(0,49,6):
            bed('pier',6*s,t,-12,.82,.82,19.7)
            bed('spring',6*s,t,7.7,1.12,1.12,.4,cap)
            bed('spur',12*s,t,-12,1,1,19)
            c.spire(x+12*s,c.b+7,z-t,1.6,5,'pinnacle')
            if t==48:
                break
            for u,h in ((6,8.1),(12,6)):
                c.arch('nave_arcade',x+s*u,c.b,z-t-3,6,h,.7,.45,pi/2,cusped=True)
            c.window('clerestory_frame',x+s*6,c.b+8.1,z-t-3,5.9,2.58,.38,pi/2)
            c.arch('nave_arcade',x+s*9,c.b,z-t,6,6,.7,.45)
            if t:
                for a in (-1,1):
                    v = t+3+a*1.86
                    bed('cot',4.35*s,v,0,2.3,1.24,.46,cap)
                    piece('counterpane',4.15*s,v,.46,1.9,1.24,.18,(145,46,51))
                    piece('pillow',5.1*s,v,.46,.42,1.1,.3,(245,224,184))
                    piece('head',5.52*s,v,0,.14,1.3,1.48,gold)
        # The spring issues above the first trough, beyond the garden door.
        bed('source',10*s,11,0,1.7,1,3.4)
        piece('spout',10*s,11.8,2.3,.42,.8,.35,gold)
        piece('fall',10*s,12.12,.67,.26,.26,1.64,water)
        for j in range(18):
            t = 12.5+2*j
            bed('trough',10*s,t,0,1.6,2,.45)
            for a in (-1,1):
                bed('lip',10*s+a*.7,t,.45,.2,2,.4,cap)
            for a in (-1,0,1):
                piece(('flow',s,j,a),10*s+a*.4,t,.45,.4,2,.22,water)
        bed('stop',10*s,47.6,0,1.6,.2,.85)
        for k in range(3):
            y,t = -3*k,6+12*k
            bed('terrace',23*s,t+6,-12,14,12,12+y,floor)
            bed('walk',14*s,t+3,-12,4,6,12+y,floor)
            bed('parapet',29.7*s,t+6,y,.6,12,1,cap)
            for j in range(15):
                level = y-(j+1)*.2 if k<2 else y
                bed('step',14*s,t+6.2+.4*j,-12,4,.4,12+level,'approach_step')
            for u in (18,22,26):
                for v in (t+5,t+9):
                    bed('planter',s*u,v,y,3,3,.56,cap)
                    piece('loam',s*u,v,y+.56,2.8,2.8,.12,(91,64,41))
                    for a in (-1,0,1):
                        for b in (-1,0,1):
                            h = .48+.12*((a+b)%3)
                            piece('bush',s*u+a*.86,v+b*.86,y+.68,.76,.76,h,(67,119+14*k,69))
                            piece('flower',s*u+a*.86,v+b*.86,y+.68+h,.32,.32,.2,
                                  (gold,(171,132,204),(242,218,199))[k])

    # Five facets. Split each tapered course along its chord so the
    # circumferential seams meet the straight heads of the lancets.
    bed('altar',0,53,0,3.4,1.6,1.1,cap)
    piece('rood',0,53,1.1,.24,.24,4,gold)
    piece('cross',0,53,3.8,2.4,.24,.24,gold)
    for i in range(6):
        a = -i*pi/5
        u,v = 9*cos(a),48-9*sin(a)
        bed('respond',u,v,-12,1.2,1.2,24)
        c.spire(x+u,c.b+12,z-v,2,8,'pinnacle')
        if i==5:
            break
        mid = a-pi/10
        r = 9*cos(pi/10)
        c.window('clerestory_frame',x+r*cos(mid),c.b,z-48+r*sin(mid),
                 18*sin(pi/10),11,.55,pi/2-mid,lights=3)
        for j in range(-144,20):
            if j<0:
                r = j%9
                lo,hi,y,h,dr = max(.02,r),r+1,(j//9)*.75,.75,0
            else:
                lo,hi,y,h,dr = 8.7-.4*j,9.3-.4*j,11+j*.45,.45,-.4
            m = sector_mesh(x,z-48,lo,hi,a-pi/5,a,c.b+y,c.b+y+h,lo+dr,hi+dr,segments=1)
            ends = m.vertices.reshape(2,2,2,3)
            for n in range(8):
                part = m.copy()
                part.vertices = (ends[:,:1]+(ends-ends[:,:1])/8+n*(ends[:,1:]-ends[:,:1])/8).reshape(-1,3)
                c.mesh('cloister_web',part,melisse=('facet',i,j,n),construction='ashlar stack',course=j+144,unit='web')
    bed('boss',0,48,18.9,1.5,1.5,1.1,cap)
    c.spire(x,c.b+20,z-48,3.4,11,'pinnacle')


def routes():
    for s in (-1,1):
        for i in range(105):
            t = .25+.5*i
            yield s*min(2,t*.6),-t,0
            if t<47:
                yield s*8.2,-t,0
        for i in range(24):
            yield s*(2.25+.5*i),-9,0
        for k in range(3):
            for i in range(30):
                yield s*14,-6.2-12*k-.4*i,-3*k-(max(0,i-14)*.2 if k<2 else 0)
            for i in range(30):
                yield s*(14.25+.5*i),-8-12*k,-3*k


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    groups = {}
    for u,v,y in routes() if samples is None else samples:
        groups.setdefault((u//6,v//6),[]).append((u,v,y+12))
    lo,hi = local.min(1),local.max(1)
    for (i,j),points in groups.items():
        mask = ((lo[:,0]<=6*i+6.001)&(hi[:,0]>=6*i-.001)&
                (lo[:,2]<=6*j+6.001)&(hi[:,2]>=6*j-.001))
        yield from blocked(local[mask],points)
