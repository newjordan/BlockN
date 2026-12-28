"""Sinai: four domed stations turning a pilgrim stair above the water gate."""
from collections import Counter
from copy import copy
from math import cos, sin, pi
import numpy as np
from .historic import sector_mesh
from .meteora import DATUM, west
from .stone_routes import blocked


def flights():
    for j in range(4):
        yield j, (-1)**j, -36+8*j, .4+j*7.8


def station(c, x, z, floor, index):
    # Use the church's spherical fan cutter at the smaller station span.
    bay = copy(c)
    bay.a, bay.r, bay.ys, bay.y_db = 3, 2.5, 3, 6
    def fan(role, mesh, host, course, **params):
        c.stone('vault', mesh.apply_translation([x,floor,z]), host, course,
                sinai='fan', station=index)
    bay.stone = fan
    bay.pendentives()
    for s in (-1,1):
        for t in (-1,1):
            c.ashlar('pier',(x+3*s,floor+1.5,z+3*t),(1,3,1),sinai='column')
        for axis,u,v in [('x',x,z+3*s),('z',z,x+3*s)]:
            c.arch('window_arch',axis,u,v,2.5,floor+3,.5,f'sinai.{index}.{axis}.{s}',1)
    for i in range(32):
        def ring(kind,r,R,a,b,role):
            mesh = sector_mesh(x,z,r,r+.55,i*pi/16,(i+1)*pi/16,floor+a,floor+b,R,R+.55)
            c.mesh(role,mesh,sinai=kind,station=index,course=round((floor+a-c.y_f)/c.pitch))
        for j in range(5):
            if j in (1,2,3) and i%4==1:
                continue
            ring('drum',2.5,2.5,6+j*.4,6.4+j*.4,'partition' if j in (1,2,3) else 'cornice')
        for j in range(9):
            a,b = j*pi/20,(j+1)*pi/20
            ring('cap',2.5*cos(a),2.5*cos(b),8+2.5*sin(a),8+2.5*sin(b),
                 'roof' if i%4 else 'cornice')
        ring('oculus',2.5*cos(b),2.5*cos(b),8+2.5*sin(b),10.8,'cornice')


def sinai(c):
    z = c.z0-c.narthex-c.outer
    for p in c.placements:
        x,y,v = p.position
        p.position = x,y+DATUM,v
    def bed(x,v,w,d,a,b,kind='rock',role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),sinai=kind)

    end = c.z1+c.rb-z+2
    width = max(18,c.W/2+c.choir_radius+1)
    c.shell('platform',-width,width,z-8,z+end,0,DATUM,.9,sinai='scarp')
    c.slab('floor',-width,width,z-8,z-c.e,DATUM,DATUM+.3,1,sinai='summit')
    c.slab('floor',-24,24,z-49,z-32,0,.4,1,cutouts=[(8,16,z-40,z-32)],sinai='court')
    for j,s,v,y in flights():
        # Hollow rock terraces; the return towers each span two flights.
        if j:
            c.shell('platform',-8,8,z+v-4,z+v+4,0,y-.4,.7,sinai='rock')
            c.slab('floor',-8,8,z+v-4,z+v+4,y-.4,y,1,sinai='bench')
        x = 12*s
        back = v+12 if j<3 else v+4
        c.shell('platform',x-4,x+4,z+v-4,z+back,0,y+7.4,.8,sinai='bastion')
        c.slab('floor',x-4,x+4,z+v-4,z+back,y+7.4,y+7.8,1,sinai=('turn',j))
        station(c,x,z+v+(4 if j<3 else 0),y+7.8,j)
        for i in range(40):
            X = s*(-7.8+.4*i)
            top = y+.195*(i+1)
            bed(X,v,.4,3,max(y,top-.6),top,('step',j,i),'floor')
            for side in (-1,1):
                if top-.6>y:
                    bed(X,v+side*1.2,.4,.6,y,top-.6)
                bed(X,v+side*1.35,.4,.3,top,top+.9,'rail','cornice')
        # Crenellated outer parapet.
        bed(15.8*s,(v-4+back)/2,.4,back-v+4,y+7.8,y+8.8)
        for k in range((back-v+4)//2):
            bed(15.8*s,v-3+2*k,.4,1,y+8.8,y+9.8,'merlon')

    for level,(n,a,b,t) in enumerate([(6,.4,6,.6),(12,10.4,15,.55),(24,17.4,21,.35)]):
        pitch = 48/n
        for i in range(n):
            x = -24+pitch*(i+.5)
            for s in (-1,1):
                bed(x+s*(pitch-t)/2,-45,t,3,a,b,'buttress')
            for k in (-1,0,1):
                c.arch('window_arch','x',x,z-45+k,pitch/2-t,b,t,f'sinai.water.{level}.{i}.{k}',1)
            bed(x,-45,pitch,3,b+pitch/2,b+pitch/2+.4,'belt','cornice')
    for i in range(48):
        bed(i-23.5,-45,1,3,22.4,22.7,('invert',i),'floor')
        for s in (-1,1):
            bed(i-23.5,-45+1.25*s,1,.5,22.7,23.6,'lip')
    for s in (-1,1):
        bed(27*s,-45,6,6,0,22.4,'tank')
        for k in (-1,1):
            bed(27*s,-45+k*2.75,6,.5,22.4,24,'rim')
            bed(24.25*s,-45+k*1.75,.5,1.5,22.4,24,'rim')
        bed(29.75*s,-45,.5,5,22.4,24,'rim')


def intact(parts):
    counts = Counter((p.parameters.get('sinai'),p.parameters.get('station')) for p in parts)
    keys = {p.parameters['opening_id'] for p in parts if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('sinai.')}
    return (len(keys)==142 and all(counts[('invert',i),None] for i in range(48)) and
            all(counts['cap',j]==288 and counts['drum',j]==136 and counts['oculus',j]==32
                and counts['fan',j]>0 and counts[('turn',j),None]
                and all(counts[('step',j,i),None] for i in range(40)) for j in range(4)))


def route():
    for v in np.arange(-48.8,-35.9,.25):
        yield -12,v,.4
    for x in np.arange(-12,-8,.25):
        yield x,-36,.4
    for j,s,v,y in flights():
        for i in range(40):
            yield s*(-7.8+.4*i),v,y+.195*(i+1)
        for x in np.arange(8.1,12,.25):
            yield s*x,v,y+7.8
            if j<3:
                yield s*x,v+8,y+7.8
        for u in np.arange(0,8,.25):
            yield 12*s,v+u,y+7.8
    for x in np.arange(-12,.1,.25):
        yield x,-4,31.6


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())
