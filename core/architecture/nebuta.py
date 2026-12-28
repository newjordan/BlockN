"""Aomori lantern palace study. Eight processional vaults flanking a dance street.
Independent fan leaves in staggered axial planes. Y up, metres.
"""
from math import cos, pi
import trimesh
from .kigumi import block, wedged_bent, tokyo
from .kenroku import sector
from .woolhall import cut_stock


def spin(a):
    return trimesh.transformations.rotation_matrix(a,[0,0,1])


def leaf():
    # Octagonal boss presents a true flat to the blind two-width socket.
    boss = trimesh.creation.annulus(.21,.65/cos(pi/8),height=.18,sections=8)
    yield 'boss',boss.apply_transform(spin(pi/8))
    x = [-.26,-.16,-.09,.09,.16,.26]
    y = [.65,.8,1.13,1.5]
    z = [-.09,-.065,.065,.09]
    yield 'socket',cut_stock(x,y,z,lambda i,j,k:not (k==1 and
        ((j==1 and i==2) or (j==2 and 1<=i<=3))))
    yield 'spoke',cut_stock(x[1:-1],y[1:]+[8],z[1:3],lambda i,j,k:j>0 or i==1)
    for i in range(12):
        r = 2+i*.5
        role = ('ink','sun','sun','gold','paper','paper','red','red','ink','sun','sun','gold')[i]
        panel = sector(-.135,.135,-.085,r,r+.5,.02)
        yield role,panel.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))


def fan(spread):
    if not 0<=spread<=1:
        raise ValueError('fan travel')
    yield 'axle',trimesh.creation.cylinder(.19,2.6,sections=48).apply_translation([0,0,-.1])
    for s in (-1,1):
        yield 'stop',trimesh.creation.annulus(.19,.43,height=.1).apply_translation([0,0,1.14*s])
    stock = list(leaf())
    for i in range(-5,6):
        pose = spin(i*.27*spread)
        pose[2,3] = i*.2
        for role,m in stock:
            yield role,m.copy().apply_transform(pose)


def gallery(h,spread):
    for role,m in fan(spread):
        yield role,m.apply_translation([0,h-.65,49.6])
    for j in range(11):
        z = 8+4*j
        yield from wedged_bent(8,z,1,h)
        for s in (-1,1):
            x = 8*s
            yield 'ishi',block(x-.6,x+.6,0,1,z-.6,z+.6)
            yield from tokyo(x,h,z,s)
            if j<10:
                for k in range(6):
                    a = z+.35+k*.63
                    yield 'renji',block(x-.09,x+.09,1,h-1,a,a+.11)
                for y in (3,h-3):
                    yield 'rail',block(x-.16,x+.16,y,y+.2,z+.2,z+3.8)
                for k in range(3):
                    a = z+1+k
                    yield 'cord',block(x*.89-.03,x*.89+.03,h-3,h,a-.03,a+.03)
                    for i in range(7):
                        m = trimesh.creation.cylinder(.39 if i in (0,6) else .44,.24,sections=12)
                        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
                        yield ('ink' if i in (0,6) else 'red' if k!=1 else 'paper'),m.apply_translation([x*.89,h-3.84+i*.24,a])
    for s in (-1,1):
        p = block(8*s-.12,8*s+.12,h+.64,h+1.1,6,48.2)
        top = p.vertices[:,1]>h+1
        p.vertices[top,1] = h+10.7-.15*p.vertices[top,0]**2
        yield 'plate',p
        yield 'hanger',block(s*7.12-.1,s*7.12+.1,h,h+.22,8,48)
        for z in range(8,49,4):
            yield 'hanger',block(s*7.12-.08,s*7.12+.08,h-.39,h,z-.08,z+.08)
    for j in range(84):
        a = 6+j*.5
        yield 'board',block(-7.8,7.8,.75,1,a,a+.5)
        for i in range(-20,20):
            for role,b,t,w in [('kawara',0,.16,.5),('arch',-.4,0,.18)]:
                if role=='arch' and j%2: continue
                if role=='kawara' and (j%21 in (0,20) or abs(i+.5)<1):
                    role = 'gold' if j%21==0 else 'red'
                m = block(i*.5,i*.5+.5,b,t,a,a+w)
                m.vertices[:,1] += h+11.1-.15*m.vertices[:,0]**2
                yield role,m


def members(spread=1):
    for x,h in [(11,20),(33,13)]:
        for role,m in gallery(h,spread):
            for side in (-1,1):
                for end in (-1,1):
                    p = m.copy()
                    p.vertices[:,(0,2)] *= end
                    yield role,p.apply_translation([side*x,0,0])
    for i in range(176):
        yield 'street',block(i*.5-44,i*.5-43.5,.65,1,-6,6)
