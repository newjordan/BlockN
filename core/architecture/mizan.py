"""Dar al-Mizan: a meridian staircase and clepsydra viaduct to the house of hours."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .dyeworks import inlet
from .historic import sector_mesh
from .waraq import X, RISE, origin, JADE, OCHRE, IRON

GOLD = (253, 188, 54, 255)
BLUE = (34, 67, 126, 255)


def dial(hour):
    """Vertical mater, eccentric rotating ecliptic and radial star pointers, local XYZ."""
    angle = -tau*hour/24
    def band(x,y,r,R,a,b,depth):
        mesh = sector_mesh(x,y,r,R,a,b,depth,depth+.12)
        mesh.apply_transform([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]])
        return mesh
    for i in range(96):
        a,b = tau*i/96,tau*(i+1)/96
        yield 'mater',i,band(0,0,3.7,4,a,b,0), GOLD if i%4 else BLUE
        yield 'rete',i,band(-.95*sin(angle),.95*cos(angle),2.66,2.85,a+angle,b+angle,-.12), OCHRE if i%8 else BLUE
        if i%4==0:
            yield 'pointer',i,band(0,0,.18,3.78,a+angle-.018,a+angle+.018,-.24), GOLD


def compose(m):
    z,f = origin(m),m.y_f+RISE
    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(X+x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def piece(tag,index,mesh,color):
        m.mesh('finial',mesh,part=tag,mizan=index)
        m.placements[-1].material = color

    def feed(tag,x,*args):
        lay(tag,x-X,*args)

    lay('threshold',-3,-.4,4,4,.4,2)
    lay('apron',1,-.5,7,12,.5,4)
    inlet(m,z,f,feed,'mizan.feed')
    lay('headwall',0,-RISE,15,1.4,RISE+5.4,12)
    lay('rill',0,5.4,17.3,.8,.16,16.6,JADE)
    for s in (-1,1):
        lay('lip',s*.5,5.4,17.3,.2,.5,16.6,OCHRE)
    for i in range(30):
        v = 9.2+.4*i
        lay('stair_bed',4,-RISE,v,6,RISE+i*.2,.4)
        for s in (-1,1):
            lay('tread',4+s*1.55,i*.2,v,2.9,.2,.4)
            lay('cheek',4+s*2.85,.2+i*.2,v,.3,.72,.4,BLUE if i%5 else GOLD)
        lay('meridian',4,i*.2,v,.2,.2,.4,GOLD)
    # Forked pavement over an open gravity race, fed from the western noria.
    for s in (-1,1):
        lay('landing',4.35,-RISE,26+s*2.8,7.3,RISE+6,4.4)
        lay('walk',24,5.5,26+s*2.8,32,.5,4.4)
    lay('channel_wall',0,-RISE,23.2,1.4,RISE+5.4,4.4)
    lay('elbow',3.75,-RISE,26,8.5,RISE+5.4,1.2)
    lay('race_bed',24,5,26,32,.4,1.2)
    lay('race',23.25,5.4,26,47.5,.16,.8,JADE)
    for i in range(9):
        x = 8+4*i
        lay('breakwater',x,-RISE,26,1,RISE+5,10)
        if i:
            for j in range(20):
                m.ring('gallery_arch','x',X+x-2,z+21.25+.5*j,1.5,f+3,.5,
                       f'mizan.span.{i}.{j}',0,.5,'span')
            for s in (-1,1):
                lay('sill',x-2,5,26+s*2.8,3,.5,4.4)
        for s in (-1,1):
            v = 26+s*4.5
            lay('shaft',x,6,v,.9,9,.9)
            for k in range(2):
                h = 9+3*k
                lay('capital',x,h-.3,v,1.15,.3,1.12,GOLD)
                if i:
                    m.ring('gallery_arch','x',X+x-2,z+v,1.55,f+h,.45,
                           f'mizan.horse.{i}.{s}.{k}',.7,.9,'instrument')
            if i:
                lay('table',x-2,6,v,1.5,1,1,BLUE)
                for j in range(12):
                    piece('scale',(i,s,j),sector_mesh(X+x-2,z+v,.12,.52,j*tau/12,(j+1)*tau/12,f+7,f+7.1),GOLD if j%2 else JADE)
                lay('gnomon',x-2,7,v,.15,.8,.15,GOLD)
    for s in (-1,1):
        lay('crest',24,15,26+s*4.5,33,.5,1,BLUE)
    for i in range(9):
        m.ring('gallery_arch','z',z+26,X+8+4*i,4,f+15.5,.5,f'mizan.cross.{i}',0,.9,'cross')
    # Clock keep; split the western footing for the water inlet.
    lay('rock',52,-RISE,26,24,RISE+5.4,24)
    for s in (-1,1):
        lay('dais',52,5.4,26+s*6.3,24,.6,11.4)
        lay('abutment',43.5,5.4,26+s*.5,7,.6,.2)
        for t in (-1,1):
            x,v = 52+s*10.5,26+t*10.5
            lay('guard',x,6,v,3,14,3)
            for j in range(4):
                lay('tooth',x+(-1)**j,20,v+(-1)**(j//2),1,1,1)
    lay('dais',60.5,5.4,26,7,.6,1.2)
    cx,cz = X+52,z+26
    lay('pool',52,5.4,26,10,.16,1.2,JADE)
    for s in (-1,1):
        lay('float',52,5.56,26+s*.29,1.5,.32,.58,GOLD)
        lay('fork',52,5.88,26+s*.29,.3,6,.24,IRON)
    lay('pivot',52,11.65,26,.46,.46,1.4,GOLD)
    hour = float(m.request.parameters['mizan'])
    for tag,index,mesh,color in dial(hour):
        piece(tag,index,mesh.apply_translation([cx,f+11.88,cz]),color)
    half = 10*tan(tau/32)
    for i in range(16):
        start = len(m.placements)
        lay('column',52+half,6,16,1,9,1)
        lay('impost',52+half,15,16,1.1,.4,1.1,GOLD)
        m.ring('gallery_arch','x',cx,z+16,half-.5,f+15.4,.5,f'mizan.door.{i}',2.6-half,1,'court')
        m.turn_by(start,tau*i/16,cx,cz)
    for i in range(12):
        start = len(m.placements)
        m.ring('gallery_arch','x',cx,cz-5,8.1,f+19,.56,f'mizan.star.{i}',0,.44,'star')
        m.turn_by(start,tau*i/12,cx,cz)
    for j in range(128):
        for k in range(33):
            a,b = k*.044,(k+1)*.044
            r,R = 10*cos(a),10*cos(b)
            u = tau*(j+.5*(k%2))/128
            piece('shell',(j,k),sector_mesh(cx,cz,r,r+.68,u,u+tau/128,f+19+10*sin(a),f+19+10*sin(b),R,R+.68),
                  GOLD if (j+2*k)%32<2 or (j-2*k)%32<2 else BLUE)
        for k in range(2):
            piece('belt',(j,k),sector_mesh(cx,cz,9.2+.8*k,10+.8*k,j*tau/128,(j+1)*tau/128,f+18,f+19),JADE)


def intact(members):
    c = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            c[t['opening_id']] += 1
        if 'mizan' in t:
            c[t['part'],t['mizan']] += 1
        if t.get('part') in ('float','fork','pivot','gnomon'):
            c[t['part']] += 1
    keys = ['mizan.feed']+[f'mizan.{tag}.{i}' for tag,n in [('cross',9),('door',16),('star',12)] for i in range(n)]
    keys += [f'mizan.span.{i}.{j}' for i in range(1,9) for j in range(20)]
    keys += [f'mizan.horse.{i}.{s}.{k}' for i in range(1,9) for s in (-1,1) for k in range(2)]
    return (all(c[key]==1 for key in keys) and (c['float'],c['fork'],c['pivot'],c['gnomon'])==(2,20,1,16) and
            all(c[tag,i]==1 for tag in ('mater','rete','pointer') for i in range(0,96,4 if tag=='pointer' else 1)) and
            all(c['belt',(j,0)]==c['belt',(j,1)]==1 and all(c['shell',(j,k)]==1 for k in range(33)) for j in range(128)) and
            all(c['scale',(i,s,j)]==1 for i in range(1,9) for s in (-1,1) for j in range(12)))


def lanes():
    yield -4,-3,0,3,6,2.1
    yield -4,5,0,5.5,6.5,2.1
    yield 3,5,0,6,9,2.1
    for i in range(30):
        yield 3,5,.2*(i+1),9+.4*i,9.4+.4*i,2.1
    yield 3,5,6,21,25,2.1
    for s in (-1,1):
        yield 4,58,6,25.66+s*.99,26.34+s*.99,2.1
    yield 57,58,6,24,28,2.1
    yield -.38,.38,5.56,1.95,26,.2
    yield 0,51,5.56,25.62,26.38,.2


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
