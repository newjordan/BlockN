"""Spic — imagined Bucovina oak harvest church, Y up, metres."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock
from .hakama_shoro import rod
from .garan import slope


def fork(w=.09):
    """Open saddle, transverse trenail and shouldered radial hammer beam."""
    if not .05 <= w <= .15:
        raise ValueError('trenail half width')
    x = [-.48,-w,w,.48]
    y = [0,.42-w,.42+w,.84]
    z = [-.48,-.22,.22,.48]
    yield 'hammer',cut_stock(x,[-3,*y],z,lambda i,j,k:
                             j==0 or (k!=1 and (i,j)!=(1,2)))
    yield 'spoke',cut_stock([-3,*x,2.4],y,z[1:3],lambda i,j,k:(i,j)!=(2,1))
    yield 'peg',block(-w,w,.42-w,.42+w,-.62,.62)


def point(i,r,y):
    a = i*np.pi/4
    return np.array([r*np.cos(a),y,r*np.sin(a)])


def mantle(r,t,y,h,n):
    """Ruled octagonal shingles. Flared skirt becomes a steep spire."""
    for i in range(8):
        for j in range(n):
            u = (j+_V)/n
            d = r+(t-r)*u
            for k in range(22):
                f = (k+_W)/22
                a,b = point(i,1,0),point(i+1,1,0)
                p = d[:,None]*((1-f[:,None])*a+f[:,None]*b)
                p[:,1] = y+h*(.52*u+.48*u*u)+.18*_U
                role = 'gold' if j in (1,n-2) else 'ridge' if k in (0,21) else 'kawara'
                yield role,solid(p)


def crossing():
    for r,t,y,h,n in [(16,10,15,7,20),(12,6,27,7,20),(8,.25,39,17,36)]:
        yield from mantle(r,t,y,h,n)
        for i in range(8):
            base = 0 if r==16 else y-12
            yield 'mast',rod(point(i,r-1,base),point(i,r-1,y-.84),.36)
            yield 'ring',rod(point(i,r-1,y-.52),point(i+1,r-1,y-.52),.29)
            yield 'knee',rod(point(i,r-1,y-6),point(i,r-3,y-3.84),.26)
            for role,m in fork():
                m.apply_transform([[np.cos(i*np.pi/4),0,-np.sin(i*np.pi/4),0],
                                   [0,1,0,0],[np.sin(i*np.pi/4),0,np.cos(i*np.pi/4),0],[0,0,0,1]])
                yield role,m.apply_translation(point(i,r-3,y-.84))
            yield 'star',rod(point(i,r-5.8,y-.4),point(i+1,r-5.8,y-.4),.23)
            yield 'strut',rod(point(i,r-5.8,y-.4),point(i,r-1,y-5),.17)
            for j in range(n):
                def bed(k):
                    u = k/n
                    return point(i,r+(t-r)*u,y+h*(.52*u+.48*u*u)-.15)
                yield 'hip',rod(bed(j),bed(j+1),.17)
            if r!=16:
                for k in range(24):
                    f = (k+.5)/24
                    a = point(i,r-2,0)*(1-f)+point(i+1,r-2,0)*f
                    yield ('lath' if k%4==0 else 'amber'),rod(a+[0,y-5,0],a+[0,y-.48,0],.12)
            else:
                for k in range(4):
                    yield 'deck',rod(point(i,15,-.12-.25*k),point(i+1,15,-.12-.25*k),.2)
                a,b = point(i,15,0),point(i+1,15,0)
                for k in range(24):
                    f = (k+_W)/24
                    p = (.01+.99*_U[:,None])*((1-f[:,None])*a+f[:,None]*b)
                    p[:,1] = .24*(_V-1)
                    yield 'board',solid(p)
    yield 'gold',rod((0,56,0),(0,61,0),.19)
    yield 'gold',rod((-1.55,59,0),(1.55,59,0),.18)


def nave():
    for j in range(72):
        z = 13+j*.45
        for s in (-1,1):
            for k in range(30):
                x = sorted((s*k*.4,s*(k+1)*.4))
                yield 'board',block(*x,-.24,0,z,z+.45)
            for k in range(32):
                x = sorted((s*k*.42,s*(k+1)*.42))
                yield slope('ridge' if k in (0,16,31) else 'kawara',*x,z,z+.45,
                            lambda x,z:(19-abs(x)*.96 if k<16 else 12-abs(x)*.43),.18)
            yield 'wall',block(11.8*s-.13,11.8*s+.13,0,3,z,z+.45)
            yield 'amber' if j%4 else 'lath',block(s*6-.1,s*6+.1,9.42,13.16,z,z+.45)
    for j in range(11):
        z = 14+j*3
        yield 'tie',block(-6.45,6.45,12.5,13,-.25+z,z+.25)
        yield 'king',rod((0,13,z),(0,19,z),.21)
        for s in (-1,1):
            for x,h in [(6,12.5),(11.8,6.9)]:
                yield 'oak',block(s*x-.25,s*x+.25,0,h,z-.25,z+.25)
            yield 'rafter',rod((0,18.8,z),(6.7*s,12.37,z),.2)
            yield 'rafter',rod((6*s,9.22,z),(13.4*s,6.04,z),.2)
            yield 'brace',rod((6*s,9,z),(3*s,12.5,z),.2)
            yield 'brace',rod((11.8*s,4,z),(9*s,7.97,z),.16)
            if j<10:
                for k in range(7):
                    a = z+.45*k
                    yield 'bench',block(*sorted([s*1.5,s*5]),.49,.63,a,a+.32)
                    for x in (2,4.5):
                        yield 'foot',block(x*s-.1,x*s+.1,0,.49,a,a+.32)
                for k in range(13):
                    a = z+(k+.5)*3/13
                    yield 'wheat' if k%3 else 'red',rod((11.8*s,3,a),(11.8*s,6.7,a),.09)
    for k in range(-30,30):
        x = (k+.5)*.4
        h = 19-.96*abs(x) if abs(x)<6.5 else 12-.43*abs(x)
        yield 'oak' if k%4 else 'red',block(x-.2,x+.2,6 if abs(x)<2 else 0,h,45,45.3)
    for j in range(6):
        yield 'tread',block(-4,4,-1.2,-.2*j,45.3+j*.46,45.76+j*.46)


def members():
    yield from crossing()
    for s in (-1,1):
        for role,m in nave():
            yield role,m.apply_scale([s,1,s])
