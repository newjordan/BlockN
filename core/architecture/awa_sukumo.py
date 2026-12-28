"""Awa sukumo procession: ten drying belfries up five courts. Y up, metres."""
from math import cos, sin, pi
import numpy as np
import trimesh
from .bonsho import rod
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock


def bearing():
    """Split on the journal diameter; two square oak pins through both cheeks."""
    for side in (-1,1):
        m = cut_stock([-.8,-.63,-.49,-.24,-.12,0,.12,.24,.49,.63,.8],
                      [0,.12,.24,.55],[-.3,-.07,.07,.3],
                      lambda i,j,k: not (3<=i<7 and j<2 or i in (1,8) and k==1))
        x,y,z = m.vertices.T
        rim = (abs(x)<=.24)&(y<=.24)
        angle = np.where(y[rim]==.24,4-x[rim]/.12,
                         np.where(x[rim]>0,y[rim]/.12,8-y[rim]/.12))*pi/8
        x[rim],y[rim] = .24*np.cos(angle),.24*np.sin(angle)
        if side<0:
            m.apply_transform(np.diag([1,-1,1,1]))
        yield 'cap' if side>0 else 'seat',m
    for x in (-.56,.56):
        yield 'peg',block(x-.07,x+.07,-.55,.74,-.07,.07)


def frame(angle):
    if abs(angle)>pi/6:
        raise ValueError('outside drying arc')
    rot = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    for s in (-1,1):
        z = 2.5*s
        for role,m in bearing():
            yield role,m.apply_translation([0,0,z])
        yield 'standard',block(-.8,.8,-7,-.55,z-.3,z+.3)
        yield 'journal',trimesh.creation.cylinder(.24,1,sections=16).apply_translation([0,0,z])
        a,b = sorted((s*1.72,s*2))
        yield 'lever',block(-2.8,4.4,-.32,.32,a,b).apply_transform(rot)
    yield 'shaft',block(-.32,.32,-.32,.32,-1.72,1.72).apply_transform(rot)
    yield 'ballast',block(-2.8,-2,-.5,.5,-1.72,1.72).apply_transform(rot)
    x,y = 4*cos(angle),4*sin(angle)
    yield 'roller',rod((x,y,-1.72),(x,y,1.72),.12)
    for j in range(32):
        z = (j-16)/10
        for k in range(16):
            h = y-.12-k*.25
            band = (j%8 in (0,7)) or (j+k)%12==0 or (j-k)%12==0
            yield 'resist' if band else 'indigo',block(x-.025,x+.025,h-.25,h,z,z+.1)


def belfry(level):
    yield from frame((level-2)*pi/12)
    for j in range(48):
        a,b = j*pi/24,(j+1)*pi/24
        yield 'stave',rod((4+1.88*cos(a),-7,1.88*sin(a)),(4+1.88*cos(a),-5.8,1.88*sin(a)),.126)
        for y in (-6.8,-6):
            yield 'hoop',rod((4+1.98*cos(a),y,1.98*sin(a)),(4+1.98*cos(b),y,1.98*sin(b)),.05)
    yield 'dye',rod((4,-7,0),(4,-5.95,0),1.78)
    for i in range(2+level//2):
        r,h = 6-i,5+i*6
        for s in (-1,1):
            yield from wedged_bent(r,s*r,h-(12 if not i else 5.2),h)
            for x in (-r,0,r):
                if not x:
                    yield 'vermillion',block(-.24,.24,h-(12 if not i else 5.2),h-.65,s*r-.24,s*r+.24)
                yield from mitesaki(x,h,s*r,s)
            yield 'plate',block(s*r-.24,s*r+.24,h,h+.4,-r,r)
            if i<1+level//2:
                yield "transfer",block(-r-.24,r+.24,h+.4,h+.8,s*(r-1)-.25,s*(r-1)+.25)
            yield 'eave',block(-r-1,r+1,h+1.8,h+2,s*(r+1.8)-.2,s*(r+1.8)+.2)
            if i:
                for j in range(-4*r,4*r):
                    x = j/4
                    yield 'renji',block(x,x+.1,h-2.6,h-.65,s*r-.05,s*r+.05)
                    yield 'plaster',block(s*r-.08,s*r+.08,h-2.6,h-.65,x,x+.25)
        last = i==1+level//2
        run = r+2.8 if last else 4
        for s in (-1,1):
            for t in (-1,1):
                yield "hip",rod((s*(r+2),h+2,t*(r+2)),(s*(r+3-run),h+(6.9 if last else 4.35),t*(r+3-run)),.23)
        yield "cross",block(-.25,.25,h-.65,h-.29,-r,r)
        yield from sori(r+3,r+3,run,5 if last else 2.45,h+1.9,rows=10)
    yield 'spire',rod((0,h-.65,0),(0,h+11,0),.32)
    for j in range(9):
        yield 'gold',rod((0,h+7+j*.36,0),(0,h+7.15+j*.36,0),1.1-.09*j)


def members():
    for i in range(5):
        y,z = 4*i,24*i
        for s in (-1,1):
            a,b = sorted((2*s,23*s))
            yield 'ishi',block(a,b,-1,y+.7,z-12,z+12)
            for j in range(96):
                t = z-12+j/4
                yield 'board',block(a,b,y+.7,y+1,t,t+.25)
            for role,m in belfry(i):
                if s>0:
                    m.apply_transform(np.diag([-1,1,1,1]))
                yield role,m.apply_translation([12*s,y+8,z])
        yield 'board',block(-2,2,-1,y+1,z-12,z+4)
        for j in range(24):
            t = z+4+j/3
            yield 'tread',block(-2,2,-1,y+1+(j+1)/6*(i<4),t,t+1/3)
