"""Awa Nami — imagined dance avenue, waves of plumb lanterns. Y up, metres."""
import numpy as np
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock
from .mino import sleeve
from .bonsho import rod
from .garan import place
from .sanmon import members as gate

SITES = [np.array([0.,8.,z]) for z in range(-30,31,6)]
TIPS = [np.array([x,4-.043*x*x,-1.25]) for x in np.arange(-8,9,2)]


def angle(i,t):
    return .36*np.sin(np.pi*t/2-i*np.pi/4)


def yoke(w=.22):
    """Two fork leaves housed through a common sole, square captive axle."""
    xs = [-.54,-w,w,.54]
    zs = [-1,-.79,-.51,.51,.79,1]
    yield 'sole',cut_stock(xs,[-2,-1.4],zs,lambda i,j,k:not(i==1 and k in (1,3)))
    for s in (-1,1):
        yield 'fork',cut_stock([-.54,-w,-.14,.14,w,.54],[-2.1,-1.4,-.14,.14,.6],
                               [s*.65-.14,s*.65+.14],
                               lambda i,j,k:(j>0 or 1<=i<=3) and (i,j)!=(2,2))
    yield 'axle',block(-.14,.14,-.14,.14,-.93,.93)
    m = sleeve(.96,.14,.26,True)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    yield 'bush',m


def arc():
    m = sleeve(.8,.265,.48,False,True)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    yield 'rocker',m
    yield 'spine',block(-.19,.19,.48,3.83,-.2,.2)
    for a,b in zip(TIPS,TIPS[1:]):
        m = block(a[0],b[0],-.17,.17,-.19,.19)
        m.vertices[:,1] += np.interp(m.vertices[:,0],[a[0],b[0]],[a[1],b[1]])
        yield 'bow',m
    for x,y,_ in TIPS:
        yield 'hook',rod([x,y,-1.5],[x,y,-.19],.075)
    for s in (-1,1):
        yield 'stay',rod([0,1,0],[6*s,2.452,0],.092)


def lamp(i):
    yield 'eye',sleeve(.18,.08,.16).apply_transform(np.array([[0,1,0,0],[0,0,1,0],[1,0,0,0],[0,0,0,1]]))
    yield 'cord',rod([0,-.15,0],[0,-.55,0],.04)
    for j in range(13):
        h = -.55-.14*j
        r = .37+.24*np.sin(np.pi*j/12)
        role = 'ink' if j in (0,12) else 'gold' if j in (3,9) else ('cream','sun')[i%2]
        yield role,rod([0,h,0],[0,h-.14,0],r)
    for k in range(-2,3):
        yield 'silk',rod([k*.07,-2.37,0],[k*.09,-2.95+.05*abs(k),0],.032)


def moving():
    for i,p in enumerate(SITES):
        for role,m in arc():
            yield role,m.apply_translation(p)
        for j,tip in enumerate(TIPS):
            for role,m in lamp(i+j):
                yield role,m.apply_translation(p+tip)


def gallery(h):
    for x in range(-8,9,4):
        for s in (-1,1):
            yield 'ishi',block(x-.52,x+.52,0,.32,4*s-.52,4*s+.52)
            yield from mitesaki(x,h,4*s,s)
        for lo,hi in ((.32,6),(6.6,h)):
            yield from place(wedged_bent(4,0,lo,hi),x,0,1)
    for s in (-1,1):
        for z in (4*s,5.6*s):
            yield 'keta',block(-9,9,h+1.8,h+2.12,z-.16,z+.16)
        yield 'keta',block(-9,9,6,6.4,4*s-.18,4*s+.18)
    for y in (.32,6.4):
        for j in range(40):
            z = j*.25-5
            yield 'board',block(-9,9,y,y+.2,z,z+.25)
        for j in range(7):
            z = -3.3+j*1.05
            for k in range(-4,4):
                x = 2*k+1
                yield 'riser',block(x-.94,x+.94,y+.2,y+.5+j*.42,z-.44,z+.44)
                yield 'mat',block(x-.94,x+.94,y+.5+j*.42,y+.59+j*.42,z-.44,z+.44)
        for j in range(89):
            x = j*.2-8.8
            yield 'baluster',block(x-.04,x+.04,y+.2,y+1.2,-4.88,-4.8)
        yield 'rail',block(-9,9,y+1.2,y+1.33,-4.94,-4.74)
    yield "tie",block(-.18,.18,h,h+.42,-3.75,3.75)
    for j in range(25):
        x = .72*(j-12)
        yield "joist",block(x-.1,x+.1,6.12,6.4,-3.82,3.82)
    for j in range(17):
        z = (j-8)*.4
        top = h+2.12+4*(1-abs(z)/6.9)**1.6
        yield 'king',block(-.14,.14,h+.42,top,z-.13,z+.13)
        yield 'purlin',block(-3-abs(z),3+abs(z),top,top+.18,z-.13,z+.13)
    yield from sori(10.9,7,6.9,4,h+2.3,10)
    yield 'ridge',block(-4,4,h+6.46,h+6.86,-.18,.18)


def members():
    yield from place(gate(),0,47)
    for s in (-1,1):
        for j in range(-1,2):
            yield from place(gallery(16-4*abs(j)),s*18,22*j,3 if s==1 else 1)
    for j in range(240):
        z = j*.3-36
        yield 'deck',block(-13,13,-.22,0,z,z+.3)
    for p in SITES:
        yield 'ishi',block(-1,1,0,.45,p[2]-1,p[2]+1)
        yield 'mast',block(-.45,.45,.45,6,p[2]-.45,p[2]+.45)
        for r,m in yoke():
            yield r,m.apply_translation(p)
    yield from moving()
