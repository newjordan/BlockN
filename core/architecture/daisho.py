"""Great bell court after Tōdai-ji. Open bents and a climbing south approach."""
from core.architectural_geometry import extrude_profile
from .hakama_shoro import bonsho, striker, yoke
from .kigumi import block
from .sanmon import AXES, irimoya
from .uto import bored


def bent(x, side):
    z = side*5
    yield 'soseki', block(x-.8,x+.8,9.62,10,z-.8,z+.8)
    post = bored(-.11,.11,-1,.3,-.55,.55,0).apply_scale([5,5,1])
    # Only the inside loop of each face follows the rising arm.
    for start in (4,12):
        post.vertices[start:start+4,1] += side*.5*post.vertices[start:start+4,2]
    yield 'hashira',post.apply_translation([x,15,z])
    a,b = sorted((side*3.5,side*8.6))
    arm = block(x-.2,x+.2,14.8,15.2,a,b)
    arm.vertices[:,1] += .5*side*(arm.vertices[:,2]-z)
    yield 'sashihijiki',arm
    for d in (7.7,8.1):
        shoe = block(x-.28,x+.28,15.2,17.78,*sorted((side*d,side*(d+.4))))
        low = shoe.vertices[:,1]<16
        shoe.vertices[low,1] += .5*side*(shoe.vertices[low,2]-z)
        yield 'shoe',shoe
    outline = [(-.5,0),(.5,0),(.5,.35),(.68,.66),(1,.82),(1,1.12),
               (.66,1.12),(.52,1.48),(.3,1.48),(.3,1.1),(-.3,1.1),
               (-.3,1.48),(-.52,1.48),(-.66,1.12),(-1,1.12),(-1,.82),(-.68,.66),(-.5,.35)]
    fork = extrude_profile(outline,.84)
    fork.vertices[:] = fork.vertices[:,[2,1,0]]*[-1,1,1]+[x,16.5,z]
    yield 'fork',fork


def ramp():
    def climb(role,l,r,b,t,start,end):
        m = block(l,r,b,t,start,end)
        m.vertices[:,1] += 1.62+(m.vertices[:,2]+60)/6
        return role,m

    for j in range(192):
        z = -60+j*.25
        yield climb('board',-3,3,-.12,0,z,z+.25)
    for x in (-2.6,0,2.6):
        yield climb('runner',x-.16,x+.16,-.52,-.12,-60,-12)
    for j in range(16):
        z = -59+j*3
        yield climb('transom',-3,3,-.88,-.52,z-.16,z+.16)
        yield climb('lintel',-3,3,3.6,3.95,z-.16,z+.16)
        yield climb('king',-.15,.15,3.95,5.25,z-.15,z+.15)
        for s in (-1,1):
            x = 2.6*s
            foot = block(x-.2,x+.2,0,.74,z-.2,z+.2)
            top = foot.vertices[:,1]>0
            foot.vertices[top,1] += (foot.vertices[top,2]+60)/6
            yield 'pile',foot
            yield climb('shaft',x-.14,x+.14,0,3.6,z-.14,z+.14)
    yield climb('ridge',-.15,.15,5.25,5.5,-60,-12)
    for s in (-1,1):
        x = 2.6*s
        yield climb('geta',x-.15,x+.15,3.95,4.2,-60,-12)
        for h in (.35,1.1):
            yield climb('rail',2.4*s-.06,2.4*s+.06,h,h+.1,-60,-12)
        for j in range(120):
            z = -60+j*.4
            for lo,hi in ((0,.35),(.45,1.1)):
                yield climb('baluster',2.4*s-.04,2.4*s+.04,lo,hi,z,z+.08)
            for k in range(13):
                l,r = sorted((s*.3*k,s*.3*(k+1)))
                role,m = (climb('taruki',*sorted((0,3.6*s)),5.5,5.66,z,z+.12) if k==12
                          else climb('kawara',l,r,5.66,5.78,z,z+.4))
                m.vertices[:,1] -= .5*s*m.vertices[:,0]
                yield role,m


def members():
    for x in range(-18,18):
        for z in range(-12,12):
            yield 'paving',block(x,x+1,9.32,9.62,z,z+1)
    for j in range(16):
        for s in (-1,1):
            for x in range(-18,18):
                yield 'ishi',block(x,x+1,j*.5825,(j+1)*.5825,11.5*s-.5,11.5*s+.5)
            for z in range(-11,11):
                yield 'ishi',block(17.5*s-.5,17.5*s+.5,j*.5825,(j+1)*.5825,z,z+1)
    yield 'fill',block(-17,17,0,9.32,-11,11)
    for side in (-1,1):
        for x in AXES:
            yield from bent(x,side)
        yield 'keta',block(-13.5,13.5,17.6,18.2,side*5-.3,side*5+.3)
        yield 'outrigger',block(-14,14,17.78,18.2,side*8.1-.32,side*8.1+.32)
        # Land under the third course of alternate fan rafters.
        for i in range(6,70,2):
            u = (2*i+1)/76-1
            cap = block(-.04,.04,18.2,19,*sorted((side*8.05,side*8.32)))
            t = (9.8-side*cap.vertices[:,2])/6.8
            cap.vertices[:,0] += u*(16.8-6.8*t)
            def soffit(q):
                return 18.2+3.8*(.48*q+.52*q*q)+.55*u**8*(1-q)**2
            top = cap.vertices[:,1]>18.3
            cap.vertices[top,1] = soffit(2/12)+(12*t[top]-2)*(soffit(3/12)-soffit(2/12))
            yield 'masu',cap
    yield 'landing',block(-4,4,0,1.62,-64,-60)
    yield from yoke()
    yield from bonsho()
    yield from striker()
    yield from irimoya()
    yield from ramp()
