"""Mudéjar palace study: three halls of woven gold, Y up in metres."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def hammer():
    """One wall standard with two shouldered through arms, pinned across grain."""
    xs = [-.5,-.09,.09,.5]
    zs = [-.45,-.18,.18,.45]
    levels = (9,12)
    ys = [0]+[h+d for h in levels for d in (-.32,-.09,.09,.32)]+[15]
    yield 'standard',cut_stock(xs,ys,zs,lambda i,j,k:
        j in (0,4,8) or not (k==1 or (i==1 and j in (2,6))))
    for h,end in zip(levels,(3.6,6)):
        yield 'arm',cut_stock([-1,*xs,end],[h-.32,h-.09,h+.09,h+.32],
            [-.32,-.18,.18,.32],lambda i,j,k: i==4 or (k==1 and not (i==2 and j==1)))
        yield 'pin',block(-.09,.09,h-.09,h+.09,-.68,.68)


def bent():
    yield from hammer()
    for a,b,h in ((.5,3.1,9),(3.32,5.5,12)):
        yield 'queen',block(b-.22,b+.22,h+.32,11.68 if h==9 else 15,-.2,.2)
        yield slope('brace',a,b,-.16,.16,
            lambda x,z: h-.66-2.4*(b-x)/(b-a),.34)
    yield 'cap',block(.5,5.28,14.6,15,-.19,.19)


def star():
    # Each side of the two squares dips at one crossing, rises at the next.
    yield 'panel',block(-2,2,15,15.18,-2,2)
    r = 1.28
    for i in range(8):
        spin = rotation_matrix(i*pi/4,[0,1,0])
        for a,b,u,v in ((-r,-.35,14.85,14.72),(-.35,.35,14.72,14.98),(.35,r,14.98,14.85)):
            _,bar = slope('lace',r-.06,r+.06,a,b,lambda x,z: u+(v-u)*(z-a)/(b-a)-.1,.1)
            yield 'gold' if i%2 else 'lapis',bar.apply_transform(spin)
        yield 'spoke',block(.18,1.22,14.78,15,-.05,.05).apply_transform(spin)
    yield 'boss',rod([0,14.45,0],[0,15,0],.23)


def lantern():
    for i in range(8):
        spin = rotation_matrix(i*pi/4,[0,1,0])
        for a,b,h,t,role in ((4.8,5.42,19.14,.46,'curb'),(4.8,5.42,25,.6,'gold'),
                             (5.42,5.8,25.32,.28,'lapis')):
            m = block(a,b,h,h+t,-1,1)
            m.vertices[:,2] *= m.vertices[:,0]*tan(pi/8)
            yield role,m.apply_transform(spin)
        for j in range(-6,7):
            w = .14 if j%3==0 else .045
            yield 'screen',block(4.93,5.29,19.6,25,j*.33-w,j*.33+w).apply_transform(spin)
        for j in range(20):
            a = .2+j*.3
            for k in range(12):
                _,m = slope('green',a,a+.3,-1+k/6,-1+(k+1)/6,lambda x,z:31.8-x,.18)
                m.vertices[:,2] *= m.vertices[:,0]*tan(pi/8)
                yield 'green' if k not in (0,11) else 'gold',m.apply_transform(spin)
    yield 'boss',rod([0,31.58,0],[0,33,0],.31)


def hall():
    yield 'floor',block(-13,13,-.4,0,-25,25)
    for s in (-1,1):
        for z in range(-24,25,4):
            yield from place(bent(),12*s,z,2 if s>0 else 0)
        for y in (7,13.8):
            yield 'frieze',block(12*s-.47,12*s+.47,y,y+.55,-24,24)
        for z in range(-22,24,4):
            for j in range(16):
                u = z-1.5+j*.2
                yield 'screen',block(12*s-.1,12*s+.1,7.55,13.8,u-.045,u+.045)
        for x in range(-8,9,4):
            yield 'jamb',block(x-.4,x+.4,0,14.6,24*s-.4,24*s+.4) if x else block(-.4,.4,8,14.6,24*s-.4,24*s+.4)
        yield 'lintel',block(-11.5,11.5,7.4,8,24*s-.33,24*s+.33)
        yield 'frieze',block(-11.5,11.5,14.6,15,24*s-.4,24*s+.4)
        for j in range(-23,23):
            u = j*.5
            yield 'plaster',block(u,u+.5,15.18,18.68-max(0,abs(u+.25)-6)*.5,24*s-.12,24*s+.12)
    for x in range(-10,12,4):
        for z in range(-22,24,4):
            if abs(x)>2 or abs(z)>2:
                yield from place(star(),x,z)
    for x in (-5.5,5.5):
        yield 'runner',block(x-.22,x+.22,14.56,15,-24,24)
    def pitch(x,z):
        return 19-.5*(abs(x)-6).clip(min=0)
    for z in range(-24,25,2):
        for s in (-1,1):
            a,b = sorted((s*(4 if abs(z)<4 else 0),s*13))
            for lo,hi in ((a,6*s),(6*s,b)):
                yield slope('rafter',lo,hi,z-.16,z+.16,lambda x,z:pitch(x,z)-.32,.32)
            if abs(z)%4==0:
                yield 'strut',block(s*5.5-.2,s*5.5+.2,15.18,18.68,z-.2,z+.2)
    for i in range(-26,26):
        for j in range(-50,50):
            if -8<=i<8 and -8<=j<8:
                continue
            yield slope('kawara',i/2,(i+1)/2,j/2,(j+1)/2,pitch,.14)
    yield from lantern()


def members():
    yield from hall()
    for s in (-1,1):
        yield from place(hall(),22*s,6,scale=.68)
