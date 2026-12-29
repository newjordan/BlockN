"""Imagined Þingvellir law courts. Five grass saddles on driftwood X bents, Y up."""
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def scarf():
    """Short centre stock hooks over both tails. Withdraw the two vertical dogs first."""
    x = [0,2.5,3.2,3.85,4.15,4.8,5.5,11]
    y = [0,.35,.65,1]
    z = [-.5,-.15,.15,.5]
    levels = [0,2,1,1,1,2,3]
    def tail(i,j,k):
        return j<levels[i] and not (i==3 and k==1)
    def bridge(i,j,k):
        u = i-6 if i>=6 else 5-i
        return j>=levels[u] and not (u==3 and k==1)
    yield 'bridge',cut_stock([-v for v in x[6:0:-1]]+x[:7],y,z,bridge)
    for s in (-1,1):
        yield from place([('tail',cut_stock(x,y,z,tail))],0,0,1-s)
        yield 'dog',block(4*s-.15,4*s+.15,-.3,1.3,-.15,.15)


def trestle():
    # At |y-5|=1 the opposing edges just clear; remove opposite cheeks in between.
    for sign in (-1,1):
        m = cut_stock([-.36,.36],[0,4,6,10],[-.4,0,.4],
                      lambda i,j,k: j!=1 or k==(sign>0))
        m.vertices[:,0] += sign*.36*(m.vertices[:,1]-5)
        yield 'leg',m
        x = sign*1.8
        yield 'ishi',block(x-.7,x+.7,-.7,0,-.7,.7)


def court(n,rise):
    end = n*4+2
    # Piecewise linear in each axis, so even twisted-looking sod courses are planar.
    def square(t):
        i = t//1
        return i*i+(2*i+1)*(t-i)
    def height(x,z):
        return 13+rise-11*square(x)/144+9*square(z/4)/(n*n)
    for j in range(-n,n+1):
        z = j*4
        for s in (-1,1):
            yield from place(trestle(),8*s,z)
        for role,m in scarf():
            yield role,m.apply_translation([0,10,z])
        for x in (-10,-6,-2,0,2,6,10):
            yield 'stud',block(x-.25,x+.25,11,height(x,z)-.9,z-.25,z+.25)
        for i in range(-12,12):
            yield slope('rib',i,i+1,z-.35,z+.35,lambda x,t:height(x,z)-.9,.9)
        for i in range(-12,12):
            yield slope('runner',i+.36,i+.64,z-2,z+2,lambda x,t:height(x,t),.26)
    for j in range(-end,end):
        yield 'floor',block(-11,11,-.95,-.7,j,j+1)
        for i in range(-12,12):
            yield slope('bark',i,i+1,j,j+1,lambda x,z:height(x,z)+.26,.16)
            for k in range(3):
                grass = ('moss','sod','heath')[(i*i+j*7+k+j//3)%3]
                yield slope(grass,i+k/3,i+(k+1)/3,j,j+1,lambda x,z:height(x,z)+.42,.32)
        for s in (-1,1):
            for k in range(4):
                x = s*(1.6+k)
                yield 'bench',block(x-.46,x+.46,-.7,.15+k*.36,j,j+1)
                yield 'seat',block(x-.45,x+.45,.15+k*.36,.28+k*.36,j,j+1)
    for s in (-1,1):
        z = s*(end-1)
        yield 'lintel',block(-10.5,10.5,8,9,z-.33,z+.33)
        for i in range(-26,27):
            x = i*.4
            yield 'screen',block(x-.14,x+.14,9,height(x,z)+.26,z-.13,z+.13)
            if i%4==0:
                yield 'band',block(x-.16,x+.16,11,13,z-.19,z+.19)
        for x in (-10,-5,5,10):
            yield 'jamb',block(x-.42,x+.42,-.7,8,z-.42,z+.42)
        for i in range(-12,12):
            yield slope('verge',i,i+1,z+s-.18,z+s+.18,lambda x,t:height(x,t)-.6,1.6)


def members():
    for i in range(-2,3):
        yield from place(court(13-3*abs(i),20-5*abs(i)),25*i,0)
