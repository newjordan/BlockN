"""Sanjō-inspired reception court. Approach from -Z, heights in metres."""
from . import shoin
from .garan import place, slope
from .kigumi import block, wedged_bent
from .phoenix import passage


def crossing():
    """Laminated lattice node: front weft, rear warp, square oak trenail."""
    for role,a,b in [('weft',-.07,0),('warp',0,.07)]:
        for s in (-1,1):
            u,v = sorted((s*.024,s*.08))
            yield role,block(u,v,-.08,.08,a,b)
            yield role,block(-.024,.024,u,v,a,b)
    yield 'peg',block(-.024,.024,-.024,.024,-.1,.09)


def screen(opening):
    if not 0<=opening<=1:
        raise ValueError('outside bypass')
    for y in (.9,3.5):
        yield 'bed',block(-2,2,y,y+.03,-.15,.15)
        a,b = (.93,.96) if y<1 else (3.46,3.5)
        for c,d in ((-.15,-.106),(-.044,.044),(.106,.15)):
            yield 'guide',block(-2,2,a,b,c,d)
    for side in (-1,1):
        for moving in (False,True):
            x = side*(.5+opening if moving else 1.5)-.5
            z = .075 if moving else -.075
            for y,h in ((.93,1.06),(3.36,3.49)):
                yield 'runner',block(x,x+1,y,h,z-.03,z+.03)
            for i in range(20):
                y = 1.06+i*.115
                yield 'slat',block(x,x+1,y,y+.115,z-.016,z+.016)
            for u in (.03,.91):
                yield 'batten',block(x+u,x+u+.06,1.06,3.36,z-.03,z-.016)
    yield 'lintel',block(-2,2,3.53,3.8,-.14,.14)
    for j in range(8):
        x = j*.5-1.75
        for i in range(3):
            y = 4.1+.5*i
            for role,m in crossing():
                yield role,m.apply_translation([x,y,0])
            yield 'warp',block(x-.08,x+.08,y-.3 if not i else y-.42,y-.08,-.07,.07)
            yield 'weft',block(x-.25 if not j else x-.42,x-.08,y-.08,y+.08,-.07,.07)
            if j==7:
                yield 'weft',block(x+.08,2,y-.08,y+.08,-.07,.07)
        yield 'warp',block(x-.08,x+.08,5.18,5.4,-.07,.07)


def approach():
    def grade(x,z):
        return (z+44)/40
    for i in range(144):
        z = -44+i/4
        yield slope('deck',-3,3,z,z+.25,lambda x,z: grade(x,z)-.12,.12)
    for x in range(-2,3):
        yield slope('stringer',x-.14,x+.14,-44,-8,lambda x,z: grade(x,z)-.4,.28)
    for j in range(9):
        z = -42+4*j
        yield slope('capbeam',-3,3,z-.2,z+.2,lambda x,t: grade(x,t)-.68,.28)
        for s in (-1,1):
            x = 2*s
            pier = block(x-.27,x+.27,-1,0,z-.2,z+.2)
            top = pier.vertices[:,1]==0
            pier.vertices[top,1] = grade(x,pier.vertices[top,2])-.68
            yield 'pier',pier
            x = 3.3*s
            yield 'ishi',block(x-.3,x+.3,-1,.22,z-.3,z+.3)
        yield from place(wedged_bent(3.3,0,.22,4.8),0,z)
        yield 'king',block(-.12,.12,4.41,6.45,z-.12,z+.12)
    yield 'ridge',block(-.15,.15,6.45,6.6,-44,-8)
    for s in (-1,1):
        x = 3.3*s
        yield 'plate',block(x-.16,x+.16,4.8,5.28,-44,-8)
        for i in range(120):
            z = -44+.3*i
            for j in range(6):
                a,b = sorted((s*j*.75,s*(j+1)*.75))
                yield slope('kawara',a,b,z,z+.3,lambda x,z: 6.6-.4*abs(x),.14)


def members(opening=1):
    for role,m in shoin.hall(1,6):
        if role in {'leaf','stile','bark','pine','needle','pull','kamoi','ranma'} and abs(m.vertices[:,2].mean())>3.9 and abs(m.vertices[:,0].mean())<10:
            continue
        yield role,m
    for s in (-1,1):
        for x in range(-8,9,4):
            yield from place(screen(opening if not x else 0),x,s*4.16)
        yield from place(shoin.hall(1,4.8),36*s,0,1)
        yield from place(passage(16,upper=False),12*s,0,0 if s>0 else 2)
    yield from approach()
