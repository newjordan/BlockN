"""Hisn al-Thalj — four snow stores and a honeycomb belvedere across the meltwater."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .waraq import X, RISE, origin, inlet, JADE, OCHRE, sector_mesh, hull
from .fidda import BLUE, GOLD, SILVER

ICE = (176,232,249,255)


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(X+x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def piece(tag,index,mesh,color):
        m.mesh('wall',mesh,part=tag,thalj=index)
        p = m.placements[-1]
        p.material = color
        p.parameters['frost_seat'] = p.position

    lay('entry',0,-RISE,6,14,RISE,6)
    inlet(m,z,f,lambda t,x,*args: lay(t,x-X,*args),'thalj.feed')
    for i in range(5):
        v,y = 12+6*i,-.45-i
        lay('pan',0,-RISE,v,6,RISE+y-.25,6)
        lay('frost',0,y-.25,v,6,.25,6,JADE)
        lay('drop',0,y,v-2.95,.8,1 if i else 6.01,.1,ICE)
        for s in (-1,1):
            lay('weir',s*1.7,y,v+2.85,2.6,.24,.3,OCHRE)
            for j in range(4):
                for k in range(5):
                    lay('cake',s*(.87+.59*j),y,v-2.3+1.07*k,.55,.13,.99,ICE)
    for s in (-1,1):
        lay('quay',s*5,-RISE,24,4,RISE,30)
        lay('bank',s*5,-RISE,48,4,RISE-.4,18)
        lay('curtain',s*17.5,-RISE,24,1,11,30)
        for k in range(15):
            lay('tooth',s*17.5,11-RISE,10+2*k,1,1.2,1)
        for v in (17,31):
            # Circular store: firebrick lining, compressed straw, stone skin.
            x = s*12
            lay('pad',x,-RISE,v,10,RISE,14)
            for j in range(36):
                def wedge(tag,k,r,R,y,h,color,taper=0):
                    a = (j+.5*(k%2))*tau/36
                    piece(tag,(s,v,j,k),sector_mesh(X+x,z+v,r,R,a,a+tau/36,f+y,f+y+h,r-taper,R-taper),color)
                for k in range(10):
                    wedge('liner',k,3,3.34,.5*k,.5,SILVER)
                    wedge('straw',k,3.34,3.84,.5*k,.5,GOLD)
                    wedge('skin',k,3.84,4.5,.5*k,.5,BLUE if k in (1,8) else OCHRE)
                    if k<8:
                        wedge('snow',k,.01,3,.5*k,.5,ICE)
                for k in range(15):
                    wedge('hood',k,3.5-.2*k,4.5-.2*k,5+.45*k,.45,BLUE if k%4==0 else SILVER,.2)
                wedge('vent',0,.5,1.5,11.75,.6,GOLD)
            # Loading stairs climb to the shoulder beneath a removable hood.
            lay("landing",x-5.8*s,0,v+6.5,1.6,5,1)
            lay("shoulder",x-4.75*s,0,v+3.5,.5,5,7)
            for k in range(30):
                lay('tread',x-5.8*s,-RISE,v-5.8+.4*k,1.6,RISE+(k+1)/6,.4)
        for v in (9.5,38.5):
            lay('return',s*12,0,v,10,4,1)
        for v in (40,56):
            lay('bastion',s*8.5,-RISE,v,3,15,4)
            for a in (-1,1):
                for b in (-1,1):
                    lay('merlon',s*8.5+a,15-RISE,v+1.5*b,1,1.2,1)
    lay('tailbed',0,-RISE,49,6,1.23,20)
    lay('tail',0,-5.25,49,6,.25,20,JADE)
    lay('foam',0,-5,39.05,.8,.55,.1,ICE)
    for i in range(18):
        m.ring('gallery_arch','x',X,z+39.5+i,3,f-3.9,.5,f'thalj.barrel.{i}',0,1,'spillway')
    lay('bridge',0,-.4,48,14,.4,18)
    # Dodecagonal horseshoe arcade. The roof steps inward one cell per course.
    half = 6*tan(tau/24)
    for i in range(12):
        start = len(m.placements)
        lay('column',half,0,42,.76,7,.76)
        lay('capital',half,4.55,42,.94,.45,.94,GOLD)
        m.ring('gallery_arch','x',X,z+42,half-.38,f+5,.36,f'thalj.arc.{i}',.35,.76,'cooling')
        lay('cornice',0,7,42,2*half,.6,1,BLUE)
        m.turn_by(start,tau*i/12,X,z+48)
    for k in range(10):
        n = 6*(11-k)
        y,r = f+7.6+.67*k,5.7-.54*k
        for j in range(n):
            a = tau*(j+.5*(k%2))/n
            b = a+tau/n
            piece('course',(k,j),sector_mesh(X,z+48,r,r+1,a,b,y,y+.67,r-.54,r+.46),
                  BLUE if j%3 else JADE)
            # Two folded cheeks and a pendant leave an open triangular niche.
            for side,t in enumerate((a,b)):
                mid = (a+b)/2
                pts = [(X+d*cos(u),h,z+48+d*sin(u)) for d,u,h in (
                    (r,t,y),(r-.25,t,y-.66),(r-.54,t,y+.67),
                    (r-.54,mid,y+.67),(r,mid,y),(r-.6,mid,y+.38))]
                piece('cell',(k,j,side),hull(pts),GOLD if (j+k)%3==0 else SILVER)
    for j in range(12):
        piece('eye',j,sector_mesh(X,z+48,.3,1.3,j*tau/12,(j+1)*tau/12,f+14.3,f+15),GOLD)


def intact(members):
    counts = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            counts[t['opening_id']] += 1
        if 'thalj' in t:
            if tuple(p.position)!=tuple(t['frost_seat']):
                return False
            counts[t['part'],t['thalj']] += 1
    keys = ['thalj.feed']+[f'thalj.barrel.{i}' for i in range(18)]+[f'thalj.arc.{i}' for i in range(12)]
    return (all(counts[key]==1 for key in keys) and all(counts['eye',j]==1 for j in range(12)) and
            all(counts[tag,(s,v,j,k)]==1 for tag,n in dict(liner=10,straw=10,skin=10,snow=8,hood=15,vent=1).items()
                for s in (-1,1) for v in (17,31) for j in range(36) for k in range(n)) and
            all(counts['course',(k,j)]==counts['cell',(k,j,0)]==counts['cell',(k,j,1)]==1
                for k in range(10) for j in range(6*(11-k))))


def lanes():
    yield -4,-3,0,0,6,2.1
    yield -4.3,4.3,0,5.5,6.5,2.1
    yield -.3,.3,5.56,1.95,9,.2
    for i in range(5):
        yield -.3,.3,-.45-i,9.1+6*i,15+6*i,.2
    yield -.3,.3,-5,39.1,59,.3
    for s in (-1,1):
        yield s*4-.6,s*4+.6,0,6,40.5,2.1
        for v in (17,31):
            for k in range(30):
                yield s*6.2-.5,s*6.2+.5,(k+1)/6,v-6+.4*k,v-5.6+.4*k,2.1
    yield -4,4,0,39.5,40.5,2.1
    yield -.6,.6,0,40,56,2.1


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
