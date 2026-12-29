"""Savonlinna ice regatta: six inverted lapstrake halls. Metres, Y up."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace
from .chichibu import spin


def keel(offset):
    """Five keel lengths. Hooks rise against pull; twin folding wedges take up slack."""
    joints = [offset+i for i in (-21,-7,7,21)]
    zs = [-32]+[z+d for z in joints for d in (-1.4,-.18,.18,1.4)]+[32]
    def owner(k,j):
        n,r = divmod(k,4)
        if r==2 and j==1:
            return None
        return n+int((r in (1,2) and j>0) or (r==3 and j==2))
    for i in range(5):
        yield 'heart' if i%2==0 else 'sap',cut_stock(
            [-.45,.45],[0,.32,.68,1],zs,lambda a,j,k: owner(k,j)==i)
    for z in joints:
        for s in (-1,1):
            m = block(-.78,.78,.32,.68,*sorted((z,z+s*.18)))
            x,_,p = m.vertices.T
            p[p==z] += .16*x[p==z]
            yield 'birch' if s==1 else 'oak',m


def profile(h,t):
    return h-(h-10)*(.26*t+.74*t*t)


def hall(h,offset):
    for role,m in keel(offset):
        yield role,m.apply_translation([0,h-1,0])
    for z in range(-32,33,4):
        yield 'tie',block(-8.45,8.45,9,9.5,z-.31,z+.31)
        yield 'mast',block(-.39,.39,9.5,h-1,z-.29,z+.29)
        for s in (-1,1):
            x = 7.8*s
            yield 'ishi',block(x-.55,x+.55,0,.5,z-.55,z+.55)
            yield 'post',block(x-.38,x+.38,.5,9,z-.4,z+.4)
            yield 'knee',brace(x,5,z,-3*s,4)
            for j in range(20):
                t = (j+(_U if s>0 else 1-_U))/20
                y = profile(h,j/20)+20*(t-j/20)*(profile(h,(j+1)/20)-profile(h,j/20))
                yield 'rib',solid(np.column_stack((s*(.45+8*t),y-.5+.5*_V,z-.2+.4*_W)))
                if j in (5,10,15):
                    yield 'web',brace(s*(.45+.4*j+2),9.5,z,-2*s,profile(h,j/20)-10)
    # Lower board relieved on its upper edge; next strake lands on the rebate.
    for j in range(20):
        a = profile(h,j/20)
        b = profile(h,(j+1)/20)
        board = cut_stock([0,.08,.4,.48],[0,.09,.18],[0,1],
                          lambda i,l,k: (i!=0 or l==0 or j==0) and (i!=2 or (l==1 and j<19)))
        x,y,_ = board.vertices.T
        y += a+(b-a)*np.minimum(x,.4)/.4+(profile(h,(j+2)/20)-b)*np.maximum(0,x-.4)/.4
        x += .45+j*.4
        for s in (-1,1):
            panel = board.copy().apply_transform(spin(0 if s==1 else np.pi))
            for k in range(-32,32):
                yield ('brass' if j in (0,19) else 'tar' if (j+k)%3 else 'blue'),panel.copy().apply_translation([0,0,k+(1-s)/2])
    for s in (-1,1):
        for i in range(-128,128):
            x,z = s*8.28,i*.25
            for role,a,b in [('red',0,3),('glass' if i%4 else 'post',3,7.5),('fir',7.5,9)]:
                yield role,block(x-.08,x+.08,a,b,z,z+.25)
        for i in range(-42,42):
            x = (i+_U)*.2
            t = np.maximum(0,(abs(x)-.45)/8)
            low = 6 if abs(i+.5)<13 else 0
            y = low+(profile(h,t)-low)*_V
            yield ('glass' if i%4 else 'red'),solid(np.column_stack((x,y,s*32.45+.18*_W)))
        for i in range(5):
            x = s*(3+i*.95)
            for k in range(-6,6):
                z = k*4.5
                top = .45+i*.4
                yield 'seat',block(x-.35,x+.35,top,top+.14,z,z+4.45)
                for d in (.2,4):
                    yield 'leg',block(x-.3,x+.3,0,top,z+d,z+d+.2)


def yacht():
    yield 'runner',block(-.16,.16,.04,.48,-5,4)
    yield 'red',block(-3,3,.48,.72,1,1.45)
    for x in (-2.7,2.7):
        yield 'runner',block(x-.08,x+.08,0,.48,.2,2.2)
    yield 'mast',block(-.11,.11,.48,12,-2.1,-1.9)
    for j in range(24):
        t = (j+_V)/24
        yield ('red' if j//4%2 else 'linen'),solid(np.column_stack((.06*_U,1+11*t,-1.9+(6-5.8*t)*_W)))


def members():
    yield 'ice',block(-68,68,-1,-.4,-74,48)
    for i in range(6):
        x = (i-2.5)*18
        rank = min(i,5-i)
        z = 8-8*rank
        for role,m in hall(20+7*rank,(-1)**i*2):
            yield role,m.apply_translation([x,0,z])
        for j in range(-144,144):
            for k in range(-2,2):
                yield 'board',block(x+k*4.5,x+(k+1)*4.5,-.4,0,z+j/4,z+(j+1)/4)
        for k in (-1,1):
            for role,m in yacht():
                yield role,m.apply_transform(spin(.72)).apply_translation([x+4*k,-.4,z-47+4*k])
