"""Fener: four turns of oil stair enclosing a direct-drive harbour light."""
from collections import Counter
from math import cos, sin, pi, tau
import numpy as np
from .historic import sector_mesh
from .kemer import Z
from .grammar import Bounds, paved_below

C = (70,Z)
D = tau/64
TOP = 48.12


def customs(m):
    for j in range(-14,14):
        m.row('paving','x',40.5,Z+j+.5,39,1,0,.12,fener='quay')
    lights = [(k*pi/2,.12,2,5,.5,f'fener.gate.{k}') for k in range(4)]
    lights += [(k*pi/12,2,.85,5,.35,f'fener.toll.{k}') for k in range(24) if k%6]
    lights += [(k*pi/12,10,.9,12,.35,f'fener.sky.{k}') for k in range(24)]
    c = (40,Z)
    m.curved('wall',c,13,.12,14,lights=lights,thick=1)
    for h in (8,14):
        m.radial('faience',c,11.9,13.35,h,h+.45)
    y,r = m.dome('bath_cap',c,14.45,12.9,.75,fener='shell')
    m.radial('faience',c,r-.6,r+.2,y,y+.6)
    for i in range(4):
        start = len(m.placements)
        for j in range(4):
            m.row('column_base','x',44+j,Z+5,1,1.5,.12,1.3,fener='desk')
            m.row('faience','x',44+j,Z+5,1,1.5,1.3,1.5)
        m.turn_by(start,i*pi/2,*c)


def drive(m):
    for i in range(10):
        x = 82.5+5*i
        for j in (-1,0,1):
            z = Z+2.5+j
            for s in (-1,1):
                m.row('wall','x',x+2.25*s,z,.5,1,0,1)
            m.arch('door_arch','x',x,z,2,1,.4,f'fener.leat.{i}.{j}',1)
    for j in range(12):
        m.row('wall','x',136,Z+j-3,12,1,0,3.4)
        for k in range(12):
            if k==11 or j in (0,11) or (not k and j not in (5,6)):
                m.row('wall','x',130.5+k,Z+j-3,1,1,3.4,9+(j+k)%2,fener='fort')
    for j in range(60):
        x = 72.5+j
        for side in (2,3):
            m.row('wall','x',x,Z+side,1,1,3.4,3.7,fener='bed')
        m.row('faience','x',x,Z+2.5,1,1,3.7,3.98,fener='jet')
        for s in (-1,1):
            m.row('wall','x',x,Z+2.5+s*.75,1,.5,3.7,4.16)
    # Jet drops tangentially inside the shaft house; the lower race drains south.
    m.row('faience','x',71.8,Z+2.5,.4,1,2.1,3.98,fener='drop')
    m.row('faience','z',Z+5.6,70,9,1,0,.05,fener='tail')
    m.row('column_base','x',70,Z,1.2,1.2,0,.68)
    for i in range(48):
        m.add('finial',(70,1.18+i,Z),(.9,1,.9),fener='spindle',link=i)
    for j in range(16):
        start = len(m.placements)
        m.add('finial',(71.8,1.58,Z),(2.8,1.02,.14),fener='blade',link=j)
        m.add('faience',(73.12,1.58,Z+.22),(.16,.72,.44))
        m.turn_by(start,j*tau/16,*C)
    for i in range(32):
        for j in range(3):
            m.mesh('column_base',sector_mesh(*C,.42+1.38*j,1.8+1.38*j,2*i*D,2*(i+1)*D,48.58,49),
                   fener='table',link=3*i+j)
    for i in range(6):
        start = len(m.placements)
        m.row('column_base','x',73,Z,1.08,1.08,49,50)
        for j in range(4):
            m.add('finial',(73,50.24+j*.48,Z),(1.05-.22*j,.48,1.05-.22*j),fener='fire')
            m.placements[-1].material = (255,108+j*35,26,255)
        m.row('faience','x',72,Z,.2,1.4,49,52)
        m.turn_by(start,i*tau/6,*C)


def lighthouse(m):
    customs(m)
    for radius in (5.5,10):
        gap = .21 if radius==10 else 0
        m.radial("wall",C,radius-1,radius,0,.12,arc=(pi+gap,3*pi-gap))
    lights = [(pi,.12,1.65,3,.45,'fener.oil'),(.27,.12,1.6,4.3,.35,'fener.feed'),
              (pi/2,.12,.8,1,.32,'fener.drain')]
    lights += [(i*pi/8,8+12*k,.78,10+12*k,.36,f'fener.slit.{i}.{k}') for k in range(4) for i in range(16)]
    m.curved('wall',C,10,.12,TOP,lights=lights,thick=1)
    m.curved('wall',C,5.5,.12,TOP,lights=[(.52,.12,1.7,4.3,.35,'fener.in'),
             (pi/2,.12,.8,1,.32,'fener.out')],thick=1)
    for k in range(4):
        h = 11.9+k*12
        m.radial('faience',C,10,10.45,h,h+.65)
    for j in range(-2,2):
        m.row('paving','x',61,Z+j+.5,2,1,0,.12,fener='sill')
    for j in range(3):
        r = 5.5+j*3.5/3
        m.mesh('paving',sector_mesh(*C,r,r+3.5/3,pi-3*D,pi,0,.12),fener='landing')
        for i in range(256):
            a = pi+i*D
            h = .12+(i+1)*.1875
            m.mesh('paving',sector_mesh(*C,r,r+3.5/3,a,a+D,max(0,h-.5),h),fener='step',link=3*i+j)
            if i<49:
                m.mesh('paving',sector_mesh(*C,r,r+3.5/3,a,a+D,TOP-.45,TOP),fener='deck',link=3*i+j)
    m.radial('faience',C,9,10.45,TOP,TOP+.6)
    lights = [(i*pi/8,TOP+.6,1.45,54,.35,f'fener.lantern.{i}') for i in range(16)]
    m.curved('wall',C,10,TOP+.6,56,lights=lights,thick=1)
    y,r = m.dome('bath_cap',C,56,9.95,.7,fener='hood')
    m.radial('faience',C,r-.45,r+.1,y,y+.45)
    drive(m)


def intact(ps):
    tags,links,keys = Counter(),Counter(),set()
    for p in ps:
        t = p.parameters
        tag = t.get('fener')
        tags[tag] += 1
        if tag and 'link' in t:
            links[tag,t['link']] += 1
        if t.get('keystone') and t['opening_id'].startswith('fener.'):
            keys.add(t['opening_id'])
    expected = dict(step=768,deck=147,blade=16,spindle=48,table=96)
    return (len(keys)==163 and links==Counter((k,i) for k,n in expected.items() for i in range(n))
            and all(tags[k]==v for k,v in dict(fire=24,jet=60,bed=120,drop=3,tail=7,desk=32).items())
            and all(tags[k]==v for k,v in dict(shell=1836,hood=1113,fort=357).items()))


def route():
    for j in range(80):
        yield 21.25+j*.5,0,.12


def faults(boxes):
    b = np.asarray(boxes)-[0,0,Z]
    near = [Bounds(l,h) for l,h in b[(b[:,0,1]<2.3)&(b[:,1,0]>21)&(b[:,0,2]<.1)&(b[:,1,2]>-.1)]]
    for x,z,y in route():
        lane = Bounds((x-.08,y,-.08),(x+.08,y+2.1,.08))
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x


def ascent_faults(tri):
    """Cast through the facets, not the overlapping boxes of angular neighbours."""
    t = tri[(abs(tri[:,:,0]-70).min(1)<10)&(abs(tri[:,:,2]-Z).min(1)<10)]
    low, high = t.min(1), t.max(1)
    for i in range(-1,305):
        a = pi+(i+.5)*D
        y = .12+min(i+1,256)*.1875
        for r in (6.3,7.25,8.2):
            x,z = 70+r*cos(a), Z+r*sin(a)
            q = t[(low[:,0]<=x)&(high[:,0]>=x)&(low[:,2]<=z)&(high[:,2]>=z)&(low[:,1]<y+2.2)&(high[:,1]>y-.01)]
            A,B,C = q.transpose(1,0,2)
            u,v = B-A,C-A
            det = u[:,0]*v[:,2]-v[:,0]*u[:,2]
            with np.errstate(divide='ignore', invalid='ignore'):
                b = ((x-A[:,0])*v[:,2]-(z-A[:,2])*v[:,0])/det
                c = ((z-A[:,2])*u[:,0]-(x-A[:,0])*u[:,2])/det
                hit = (b>=0)&(c>=0)&(b+c<=1)
                h = (A[:,1]+b*u[:,1]+c*v[:,1])[hit]-y
            if not (abs(h)<.01).any() or ((h>.01)&(h<2.2)).any():
                yield i,r,h
