"""Saimaa, imagined cathedral of church boats near Kerimäki. Metres, Y up."""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def davit():
    """Through-arm locked across both cheeks by opposed sliding wedges."""
    xs = [-.5,-.16,.16,.5]
    ys = [0,7,7.2,7.5,7.7,10]
    zs = [-.5,-.22,.22,.5]
    yield 'mast',cut_stock(xs,ys,zs,lambda i,j,k: not (
        k==1 and 1<=j<=3 or i==1 and j==2))
    yield 'davit',cut_stock([-1,-.16,.16,3],ys[1:-1],zs[1:-1],
                            lambda i,j,k: (i,j)!=(1,1))
    for upper in (False,True):
        m = block(-.16,.16,7.2,7.5,-.75,.75)
        v = m.vertices
        mask = v[:,1]==(7.2 if upper else 7.5)
        v[mask,1] = 7.35+.12*v[mask,2]
        yield ('birch' if upper else 'oak'),m


def boat(lift):
    # Bent strakes: sheer rises towards the stems as the waterlines pinch in.
    def shell(x0,x1,y0,y1,z0,z1):
        m = block(x0,x1,y0,y1,z0,z1)
        v = m.vertices
        # Match diagonals across warped inner and outer plank faces.
        faces = m.faces.copy()
        faces[(faces>=4).all(axis=1)] = faces[(faces<4).all(axis=1),::-1]+4
        m.faces = faces
        t = v[:,2]/12
        v[:,0] *= (.16+1.52*(1-(1-v[:,1]/1.5)**2))*(1-.94*t**2)
        v[:,1] += lift+1.5*t**4
        return m
    for i in range(48):
        z = i/2-12
        yield 'keel',shell(-1,1,-.06,0,z,z+.5)
        for sign in (-1,1):
            a,b = sorted((sign*.94,sign))
            for j in range(10):
                yield ('ivory' if j==9 else 'pine'),shell(a,b,j*.15,j*.15+.15,z,z+.5)
            a,b = sorted((sign*.85,sign*.94))
            for j in range(5):
                yield 'rib',shell(a,b,j*.3,j*.3+.3,z,z+.08)
    for z in range(-9,10):
        if abs(z)!=6:
            yield 'thwart',shell(-.85,.85,1.14,1.24,z-.15,z+.15)
    for z in (-6,6):
        y = lift+1.5/16-.06
        yield 'sling',block(-1.55,1.55,y-.16,y,z-.12,z+.12)
        for x in (-1.45,1.45):
            yield 'rope',block(x-.05,x+.05,y,7,z-.05,z+.05)


def nave(extra,lift):
    yield from boat(lift)
    for z in (-6,6):
        for sign in (-1,1):
            yield from place(davit(),4*sign,z,1+sign)
    def height(x,z):
        return 11+extra+(7-np.abs(x))*1.45
    for z in range(-15,16,3):
        yield 'tie',block(-6.4,6.4,10,10.5,z-.22,z+.22)
        yield 'king',block(-.22,.22,10.5,height(0,z),z-.2,z+.2)
        for s in (-1,1):
            x = s*6
            yield 'post',block(x-.28,x+.28,-2,10,z-.28,z+.28)
            yield 'queen',block(x-.2,x+.2,10.5,height(x,z),z-.2,z+.2)
            yield from diagonal(s,z,extra)
            yield slope('principal',*sorted((0,s*7)),z-.21,z+.21,height,.42)
    for s in (-1,1):
        for i in range(40):
            a,b = sorted((s*i*.175,s*(i+1)*.175))
            yield slope('lath',a,a+.09,-16,16,lambda x,z:height(x,z)+.42,.1)
            for j in range(80):
                z = j*.4-16
                yield slope(('slate','tar','slate','blue')[(i*3+j*7+i*j)%4],a,b,z,z+.395,
                            lambda x,z:height(x,z)+.52,.1)
        for j in range(120):
            z = j*.25-15
            x = s*6.34
            yield 'red',block(x-.06,x+.06,0,height(x,z),z,z+.243)
        for j in range(16):
            x = s*(3+j*.2)
            yield 'board',block(x-.1,x+.1,-.22,0,-18,16)
        for z in range(-18,17,2):
            yield 'joist',block(*sorted((s*3,s*6.2)),-.5,-.22,z-.12,z+.12)
            for x in (3.2,5.7):
                yield 'pile',block(s*x-.16,s*x+.16,-2,-.5,z-.16,z+.16)
        for end in (-1,1):
            z = 15.4*end
            for i in range(32):
                x = s*(i+.5)*.19
                yield 'red',block(x-.092,x+.092,10,height(x,z),z-.08,z+.08)
                if i%3==0:
                    yield 'ivory',block(x-.05,x+.05,9.5+(.3 if i%2 else 0),height(x,z),
                                        z+end*.12-.04,z+end*.12+.04)
            yield slope('ivory',*sorted((0,s*7)) ,z-.12,z+.12,lambda x,z:height(x,z)-.32,.32)
    for end in (-1,1):
        z = end*15.7
        for i in range(24):
            angle = i*np.pi/12
            for role,a,b,w in [("gold",.15,1.8,.04),("ivory",1.8,2.1,.26)]:
                m = block(a,b,-w,w,-.1,.1)
                m.vertices[:,:2] = m.vertices[:,:2] @ [[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]]
                yield role,m.apply_translation([0,15+extra/2,z])
    yield 'ridge',block(-.17,.17,21.5+extra,22+extra,-16,16)


def diagonal(s,z,extra):
    yield slope('brace',*sorted((s*.22,s*5.8)),z-.16,z+.16,
                 lambda x,z:10.5+(5.8-abs(x))*(1.1+extra/6),.42)


def members():
    for x,h,lift in [(-15,0,1),(0,5,3.5),(15,0,2.3)]:
        yield from place(nave(h,lift),x,0)
    yield 'lake',block(-26,26,-2.3,-2,-22,19)
