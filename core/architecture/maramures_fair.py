"""Maramureș winter fair, imagined stepped procession street. Metres, Y up."""
from .kigumi import block
from .woolhall import cut_stock, brace


def bent(draw=.008):
    """Installed shape: pin snakes down toward the post shoulder in each prong."""
    xs = [i/10 for i in range(-5,6)]
    ys = [5,5.41,5.59,6]
    zs = [-4,-3.5,-3.09,-2.91,-2.5,2.5,2.91,3.09,3.5,4]

    def bore(m):
        for p in m.vertices:
            if abs(p[1]-5.5)<.1 and abs(p[0])<=.5:
                p[1] += (0,-draw,0,draw)[round(10*p[0]+5)%4]
        return m

    yield 'lintel',bore(cut_stock(xs,ys,zs,lambda i,j,k:
        k in (0,4,8) or (i//2%2 and not (j==1 and k in (2,6)))))
    for z in (-3,3):
        yield 'fork',bore(cut_stock(xs,[0,*ys],[z-.5,z-.09,z+.09,z+.5],lambda i,j,k:
            not j or (not i//2%2 and not (j==2 and k==1))))
        yield 'pin',bore(cut_stock([-.72,*xs,.72],ys[1:3],[z-.09,z+.09],lambda *a: True))


def gallery():
    for i in range(9):
        x = 2.5*i
        for role,m in bent():
            yield role,m.apply_translation([x,0,0])
        for s in (-1,1):
            m = block(x-.16,x+.16,5.96,6.24,-4.3,0)
            m.vertices[:,1] += (m.vertices[:,2]+4)*.8
            m.vertices[:,2] *= s
            if s<0:
                m.invert()
            yield 'rafter',m
            yield 'knee',brace(x,3.4,3*s,1.6 if i<8 else -1.6,1.6)
    for i in range(80):
        x = i/4
        yield 'board',block(x,x+.25,-.24,0,-4,4)
        for s in (-1,1):
            yield 'pale',block(x,x+.1,0,1.2,s*3-.08,s*3+.08)
            for k in range(20):
                z = k*.22
                m = block(x,x+.25,9.44,9.55,*sorted([s*z,s*(z+.22)]))
                m.vertices[:,1] -= s*.8*m.vertices[:,2]
                yield 'kawara',m
    for s in (-1,1):
        yield 'rail',block(0,20,1.2,1.4,3*s-.14,3*s+.14)
        yield 'sill',block(0,20,-.6,-.24,3*s-.32,3*s+.32)
    yield 'ridge',block(0,20,9.55,9.84,-.18,.18)


def hood(r,t,h,rise):
    for side in range(4):
        for i in range(24):
            for j in range(24):
                m = block(j/12-1,(j+1)/12-1,h,h+.16,i/24,(i+1)/24)
                x,y,z = m.vertices.T
                y += rise*z
                z[:] = r+(t-r)*z
                x *= z
                m.invert()
                for _ in range(side):
                    x[:],z[:] = z.copy(),-x
                yield 'ridge' if j==0 else 'kawara',m


def tower(levels):
    yield 'board',block(-6,6,-.6,0,-7,7)
    for s in (-1,1):
        for x in (-5,-2.5,0,2.5,5):
            z = 5*s
            yield 'oak',block(x-.52,x+.52,0,11,z-.52,z+.52)
            for i in range(14):
                y = 1+i*.6
                for d in (-1,1):
                    for u in (-1,1):
                        yield 'carving',brace(x+d*.16,y,z+s*.58,d*u*.32,.3).apply_translation([0,.15*(1-u),0])
            yield 'knee',brace(x,8,z,-2 if x>0 else 2,2.4)
        yield 'tie',block(-6,6,10.4,11,5*s-.55,5*s+.55)
        yield 'tie',block(5*s-.5,5*s+.5,10.4,11,-6,6)
    for level in range(levels):
        h,r = 11+7*level,5-level
        yield 'floor',block(-r-1,r+1,h,h+.4,-r-1,r+1)
        for s in (-1,1):
            for i in range(-r,r+1):
                for a in range(2):
                    x,z = (i,s*r) if a else (s*r,i)
                    if a or abs(i)<r:
                        yield 'mast',block(x-.17,x+.17,h+.4,h+7,z-.17,z+.17)
            for i in range(-4*r,4*r):
                for a in (0,1):
                    x,z = (i/4,s*r) if a else (s*r,i/4)
                    yield 'baluster',block(x,x+.12,h+.4,h+2,z,z+.12)
            for y in (h+2,h+3.7,h+6.7):
                yield 'rail',block(-r,r,y,y+.3,s*r-.2,s*r+.2)
                yield 'rail',block(s*r-.2,s*r+.2,y,y+.3,-r,r)
        yield from hood(r+2,r-1,h+4,3)
    h = 11+7*levels
    yield from hood(6-levels,.22,h,15)
    yield 'spire',block(-.23,.23,h,h+18,-.23,.23)
    yield 'gold',block(-1,1,h+16.8,h+17,-.14,.14)


def members():
    for i in range(-2,3):
        x,y = 32*i,8-4*abs(i)
        yield 'ishi',block(x-6,x+6,-4,y-.6,-7,7)
        for role,m in tower(4-abs(i)):
            yield role,m.apply_translation([x,y,0])
        if i<2:
            slope = .2 if i<0 else -.2
            for role,m in gallery():
                m.vertices[:,1] += slope*m.vertices[:,0]
                yield role,m.apply_translation([x+6,y,0])
            for j in range(9):
                for s in (-1,1):
                    a = x+6+j*2.5
                    pier = block(a-.5,a+.5,-4,y+j*2.5*slope-.6,3*s-.55,3*s+.55)
                    for v in pier.vertices:
                        if v[1]>-4:
                            v[1] += slope*(v[0]-a)
                    yield 'ishi',pier
