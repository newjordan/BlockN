"""Nidaros Saks — imagined pine pilgrim longhall with two ridge belfries."""
import numpy as np
from .woolhall import block, cut_stock


def scissors(pin=.18):
    """Cut on diagonal coordinates a=x-y+21, b=x+y-21. Clip feet level."""
    if not 0 < pin < .6:
        raise ValueError('lost lap')
    grid = [-.6,-pin,pin,.6]
    z = [-.45,0,.45]
    def set_out(m):
        a,b,_ = m.vertices.copy().T
        a[a==18] = 18+b[a==18]
        b[b==-18] = -18+a[b==-18]
        m.vertices[:,0] = (a+b)/2
        m.vertices[:,1] = 21+(b-a)/2
        return m
    yield 'sun',set_out(cut_stock(grid,[-18,*grid,10],z,lambda i,j,k:
        j in (0,4) or (k==0 and (i,j)!=(1,2))))
    yield 'moon',set_out(cut_stock([-10,*grid,18],grid,z,lambda i,j,k:
        i in (0,4) or (k==1 and (i,j)!=(2,1))))
    yield 'drift',set_out(cut_stock(grid[1:3],grid[1:3],[-.8,*z,.8],lambda *_:True))


def saddle(draft=.07):
    """Two kerfs flare upward inside the saddle; model the seated state."""
    if not 0 < draft < .1:
        raise ValueError('wedge breakout')
    x = [-1,-.65,-.35,-.21,.21,.35,.65,1]
    z = [-.8,-.42,.42,.8]
    def flare(m):
        for p in m.vertices:
            if p[1] > 10 and .3 < abs(p[0]) < .4:
                p[0] += np.sign(p[0])*(p[1]-10)*draft
        return m
    yield 'mast',flare(cut_stock(x,[1,10,12],z,lambda i,j,k:
        not j or (k==1 and i in (1,3,5))))
    yield 'shoe',flare(cut_stock([-1.7,*x,1.7],[10,12],z,lambda i,j,k:k!=1 or not 2<=i<=6))
    for i in (2,4):
        yield 'birch',flare(cut_stock(x[i:i+2],[10,12],z[1:3],lambda *_:True))


def roof(x0,x1,h,slope):
    for s in (-1,1):
        def rake(m):
            m.vertices[:,1] += h-slope*(abs(m.vertices[:,0])-x0)
            return m
        a,b = sorted((s*x0,s*x1))
        yield 'rafter',rake(block(a,b,0,.55,-.46,.46))
        for i in range(2*x0,2*x1):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(-6,6):
                yield ('tar','kawara','umber')[(i+j//3)%3],rake(block(a,b,.55,.71,j/3,(j+1)/3))
        a,b = sorted((s*(x1-.24),s*x1))
        yield 'ochre',rake(block(a,b,-.12,.55,-2,2))


def frame():
    yield from scissors()
    yield from roof(0,11,31,1)
    yield from roof(9,17,16,1)
    yield from roof(16,21,7,.68)
    yield 'ridge',block(-.3,.3,31.65,32.4,-2,2)
    for s in (-1,1):
        for role,m in saddle():
            yield role,m.apply_translation([9*s,0,0])
        for x,h,r in ((10.2,20.8,.48),(16,9,.48),(20,4.28,.32)):
            a = x*s
            if x!=10.2:
                yield 'post',block(a-r,a+r,1,h,-r,r)
            else:
                yield 'post',block(a-r,a+r,12,h,-r,r)
            foot = 9*s if x==10.2 else a
            yield 'ishi',block(foot-1.1,foot+1.1,0,1,-1,1)
            for y in (12 if x==10.2 else 1,h-1.4,h-.9):
                yield 'ochre',block(a-r-.06,a+r+.06,y,y+.19,-r-.06,r+.06)
            yield 'sill',block(a-r,a+r,h-.48,h,-2,2)
        for x,y,h in ((16,1,8.52),(10.2,15.51,20.32)):
            a = s*x
            for i in range(-8,8):
                if abs(i)>2 or y==1:
                    yield 'stave',block(a-.14,a+.14,y,h,i/4,(i+1)/4)
                else:
                    yield 'amber',block(a-.08,a+.08,y,h,i/4,(i+1)/4)
                yield 'rib',block(a-.2,a+.2,y,h,i/4,i/4+.04)
        for x in (3,5,12):
            a = s*x
            yield 'bench',block(a-.46,a+.46,1.65,1.83,-1.95,1.95)
            for t in (-1,1):
                yield 'leg',block(a-.37,a+.37,1,1.65,t-.1,t+.1)
    for i in range(-40,40):
        yield 'board',block(i/2,(i+1)/2,.7,1,-2,2)


def belfry():
    for i in range(-4,4):
        yield "sill",block(-4,4,32.4,32.8,i,i+1)
    for y,r,rise in ((32,5,5),(37,3,4),(41,2,9)):
        for turn in range(4):
            def rotate(m):
                for _ in range(turn):
                    m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
                return m
            for i in range(-3,4):
                x = i*r/5
                yield 'post',rotate(block(x-.12,x+.12,(32.4 if y==32 else y-3.2),y+1,r*.68,r*.68+.23))
            for i in range(12):
                for j in range(-6,6):
                    m = block(j/6,(j+1)/6,0,.17,i/12,(i+1)/12)
                    x,h,t = m.vertices.T
                    h += y+1+t*(rise-1)
                    t[:] = r*(1-.94*t)
                    x *= t
                    m.invert()  # inward roof run reverses winding
                    yield 'ochre' if not i else 'tar',rotate(m)
    yield 'gold',block(-.16,.16,50,53,-.16,.16)
    yield 'gold',block(-1,1,51.8,52.1,-.16,.16)


def members():
    for z in range(-40,41,4):
        for role,m in frame():
            yield role,m.apply_translation([0,0,z])
    for s in (-1,1):
        for role,m in belfry():
            yield role,m.apply_translation([0,0,s*24])
        z = s*41
        for i in range(-32,32):
            a,b = i/2,(i+1)/2
            x = max(abs(a),abs(b))
            h = (31 if x<=9 else 25)-x
            yield 'gable',block(a,b,7 if x<=2 else 1,h,z-.2,z+.2)
            if i%2==0:
                yield 'nuki',block(a,a+.14,7 if x<=2 else 1,h,z-.31,z+.31)
        for t in (-1,1):
            for i in range(3):
                a = t*(2.2+i*.5)
                yield 'ochre',block(a-.2,a+.2,1,8+i,z-.55,z+.55)
            for i in range(9):
                a = t*(9-i)
                yield 'ochre',block(a-.5,a+.5,21+i,22+i,z-.5,z+.5)
        yield 'gold',block(-3.5,3.5,7,7.6,z-.56,z+.56)
