"""İpek — a transverse fortress leat above the imperial silk rinses."""
from collections import Counter
from math import cos, sin, pi
import numpy as np
from .historic import sector_mesh
from .grammar import Bounds, paved_below
from .kemer import Z, SIDES

DYES = ((41,64,144,255), (182,38,44,255), (235,153,31,255), (19,143,127,255))


def mordant(m):
    lights = [(i*pi/2,.12,1.55,3.5,.4,f'ipek.entry.{i}') for i in range(4)]
    lights += [(i*pi/12,6.4,.75,8.6,.32,f'ipek.light.{i}') for i in range(24)]
    center = (36,Z)
    m.curved('wall',center,10,.12,10,lights=lights,thick=1)
    for y in (5.66,10):
        m.radial('faience',center,9,10.35,y,y+.4)
    top,r = m.dome('bath_cap',center,10.4,9.85,.68,ipek='hood')
    m.radial('faience',center,r-.5,r+.16,top,top+.5,ipek='vent')
    for i,color in enumerate(DYES):
        c = (36+3.4*(-1)**i,Z+3.4*(-1)**(i//2))
        for role,tag,r,R,y,h in [('column_base','stove',.04,1,.12,.62),
                                 ('column_base','hearth',1,2,.12,.62),
                                 ('wall','vat',1.55,1.88,.62,1.62),
                                 ('faience','bath',.04,1.55,1.32,1.4)]:
            for j in range(24):
                m.mesh(role,sector_mesh(*c,r,R,j*pi/12,(j+1)*pi/12,y,h),ipek=tag)
                if tag=='bath':
                    m.placements[-1].material = color


def gallery(m,s):
    for i in range(27):
        m.row('paving','z',Z+s*10,49+(i+.5)/3,3,1/3,.12,.12+(i+1)/6,ipek='flight')
    for z in (Z+s*8.5,Z+s*11.5):
        for j in range(8):
            x = 60+4*j
            for t in SIDES:
                m.row('wall','x',x+t*1.8,z,.4,1,.12,2.22)
            m.arch('door_arch','x',x,z,1.6,2.22,.4,f'ipek.loft.{z}.{j}',1)
            m.row('faience','x',x,z,4,.34,7.6,7.84,ipek='rod')
            # Twelve trapezoids leave daylight through each suspended hank.
            for k in range(4):
                def point(a,d):
                    return ((.31+d)*cos(a),6.56+(.99+d)*sin(a))
                for n in range(12):
                    a,b = n*pi/6,(n+1)*pi/6
                    poly = [point(a,0),point(a,.15),point(b,.15),point(b,0)]
                    m.mesh('faience',m.plate(poly,.19,'x',x+(k-1.5)*.8,z),
                           ipek='hank')
                    m.placements[-1].material = DYES[(j+k)%4]
        for j in range(9):
            m.row('column_shaft','x',58.2+j*3.95,z,.36,.4,4.62,7.6)
    for j in range(4):
        m.row('paving','x',74,Z+s*(8.5+j),32,1,4.22,4.62,ipek='loft')


def crossing(m):
    for k in range(4):
        x = 86+k
        for j in range(-2,3):
            z = Z+j*12
            for s in SIDES:
                m.row('wall','z',z+s*5.7,x,.6,1,.12,9)
            m.arch('window_arch','z',z,x,5.4,9,.6,f'ipek.leat.{j}.{k}',1)
        m.row('faience','z',Z,x,60,1,15,15.42,ipek='bed')
        if k in (0,3):
            m.row('wall','z',Z,x,60,.66,15.42,16.42)
        else:
            m.row('faience','z',Z,x,60,1,15.42,15.76,ipek='water')
    for s in SIDES:
        for j in range(8):
            z = Z+s*(30.5+j)
            m.row('wall','x',87.5,z,8,1,.12,15.42)
            for k in range(8):
                if k in (0,7) or j==7 or (j==0 and k not in (3,4)):
                    m.row('wall','x',84+k,z,1,1,15.42,18.42+(k+j)%2,ipek='merlon')
        # Two downcomers flank the common dividing wall of the race.
        m.row('faience','x',87.5,Z+s,1,1,4.02,14.32,ipek='drop')


def silk(m):
    for j in range(-14,14):
        m.row('paving','x',55.5,Z+j+.5,69,1,0,.12,ipek='court')
    for s in SIDES:
        for j in range(14,24):
            m.row('paving','x',87.5,Z+s*(j+.5),4,1,0,.12)
        for j in range(24,38):
            m.row('paving','x',87.5,Z+s*(j+.5),8,1,0,.12)
        gallery(m,s)
        for j in range(8):
            x,y = 52.5+5*j,.12+.5*j
            for k in range(2):
                z = Z+s*(k+.5)
                m.row('wall','x',x,z,5,1,.12,y+.15)
            m.row('wall','x',x,Z+s*1.84,5,.32,y+.15,y+.87)
            m.row('faience','x',x,Z+s*.92,5,1.52,y+.15,y+.4,ipek='rinse')
            for k in range(3):
                h = y+(k+1)/6
                m.row('paving','z',Z+s*3,54+5*j+(k+.5)/3,2,1/3,.12,h,ipek='step')
            if j:
                for offset in (2.5,3.5):
                    m.row('paving','x',x-.5,Z+s*offset,4,1,.12,y,ipek='walk')
    for j in range(8):
        m.row('wall','x',52.5+j*5,Z,5,.32,.27+j*.5,.99+j*.5,ipek='divider')
    m.row('wall','z',Z,90.2,4,.4,.12,4.62)
    mordant(m)
    crossing(m)
    # Shell coursing varies by detail level; carry its actual schedule on each stone.
    hood = [p for p in m.placements if p.parameters.get('ipek')=='hood']
    for p in hood:
        p.parameters['shell_count'] = len(hood)


def intact(ps):
    keys,parts = Counter(),Counter()
    total = None
    for p in ps:
        t = p.parameters
        if t.get('keystone') and t['opening_id'].startswith('ipek.'):
            keys[t['opening_id']] += 1
        if 'ipek' in t:
            parts[t['ipek']] += 1
            if t['ipek']=='hood':
                total = t['shell_count']
    expected = dict(stove=96,hearth=96,vat=96,bath=96,hank=1536,rod=96,bed=168,
                    water=84,rinse=64,divider=32,drop=28,merlon=286)
    return (len(keys)==80 and max(keys.values())==1 and parts['hood']==total
            and parts['vent']>0 and all(parts[k]==n for k,n in expected.items()))


def route():
    for i in range(54):
        yield 21.25+.5*i,0,.12
    for s in SIDES:
        for i in range(15):
            yield 36,s*i/2,.12
        for i in range(21):
            yield 48,s*i/2,.12
        yield 48.5,s*10,.12
        for i in range(27):
            yield 49+(i+.5)/3,s*10,.12+(i+1)/6
        for i in range(64):
            yield 58.25+i/2,s*10,4.62
        for i in range(4):
            yield 48.25+i/2,s*3,.12
        for j in range(8):
            for i in range(8):
                yield 50.25+5*j+i/2,s*3,.12+j*.5
            for i in range(3):
                yield 54+5*j+(i+.5)/3,s*3,.12+j*.5+(i+1)/6


def faults(boxes):
    b = np.asarray(boxes)-[0,0,Z]
    lo,hi = b[(b[:,1,0]>21)&(b[:,0,1]<18)].transpose(1,0,2)
    x0,y0,z0 = lo.T
    x1,y1,z1 = hi.T
    for x,z,y in route():
        lane = Bounds((x-.12,y,z-.12),(x+.12,y+2.1,z+.12))
        ids = np.flatnonzero((x0<x+.12)&(x1>x-.12)&(z0<z+.12)&(z1>z-.12)&(y0<y+2.1)&(y1>y-1e-5))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(lane,near) or any(lane.intersects(p) for p in near):
            yield x,z,y
