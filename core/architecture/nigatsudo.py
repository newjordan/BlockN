"""Nigatsudō study: roofed ascent to an Omizutori torch stage. Y up, metres."""
from . import kondo
from .garan import place, slope
from .kigumi import block


def bent():
    """Two fork heads capture one projecting beam; tusks bear on downhill faces."""
    end = -21
    for z, foot in [(-18, 4), (-14, 12)]:
        yield 'ishi', block(-.72,.72,foot,foot+.5,z-.72,z+.72)
        yield 'mast', block(-.5,.5,foot+.5,16.5,z-.5,z+.5)
        for a,b in [(-.5,-.25),(.25,.5)]:
            yield 'fork', block(a,b,16.5,17.5,z-.5,z+.5)
        yield 'arm', block(-.25,.25,16.5,17.5,end,z-.7)
        for a,b in [(16.5,16.84),(17.16,17.5)]:
            yield 'lip', block(-.25,.25,a,b,z-.7,z-.5)
        yield 'tusk', block(-.76,.76,16.84,17.16,z-.7,z-.5)
        end = z-.5
    yield 'arm', block(-.25,.25,16.5,17.5,end,-12.8)


def balcony():
    for x in kondo.OUTER:
        yield from place(bent(),x,0)
        for z in (-18,-14):
            if x<14:
                for y in range(14 if z==-14 else 6,16,2):
                    yield 'girt', block(x+.5,x+3.5,y,y+.36,z-.16,z+.16)
        # Doubled diagonal shores rising towards the free nose.
        for a in (-.24,.02):
            yield slope('shore',x+a,x+a+.22,-20.9,-18.5,lambda x,z: 16-(z+20.9)*1.5,.5)
    for i in range(11):
        z = -20.9+i*.79
        yield 'sleeper',block(-16.8,16.8,17.5,17.82,z-.1,z+.1)
    for i in range(112):
        x = -16.8+.3*i
        yield 'deck',block(x,x+.3,17.82,18,-21,-12.8)
    for s in (-1,1):
        for i in range(8):
            x = s*(2.5+2*i)
            yield 'newel',block(x-.1,x+.1,18,19.4,-20.85,-20.65)
            yield 'gilt',block(x-.12,x+.12,19.4,19.52,-20.87,-20.63)
            if i<7:
                for y in (18.15,18.67,19.12):
                    yield 'rail',block(x+s-.9,x+s+.9,y,y+.12,-20.81,-20.69)
        yield 'rail',block(s*16.5-.08,s*16.5+.08,19.12,19.24,-20.65,-12.8)
        for z in (-19,-17,-15,-13):
            yield 'newel',block(s*16.5-.1,s*16.5+.1,18,19.12,z-.1,z+.1)
        for i in range(5):
            x = s*(4+2.8*i)
            yield slope('torch',x-.09,x+.09,-23,-19,lambda x,z: 20.1178-(z+23)*.38,.18)
            for j in range(9):
                yield 'brush',block(x-.36+j*.08,x-.28+j*.08,19.92,20.45-(j-4)**2*.016,-23.6,-23)


def ascent():
    def grade(x,z):
        return (57+z)/2
    for i in range(100):
        z = -57+.36*i
        # Sawtooth packing over two continuous inclined stringers.
        for x in (-2.12,2.12):
            pack = block(x-.18,x+.18,0,.18*i+.01,z,z+.36)
            low = pack.vertices[:,1] == 0
            pack.vertices[low,1] = grade(x,pack.vertices[low,2])-.2
            yield 'pack',pack
        yield 'tread',block(-2.4,2.4,.18*i+.01,.18*(i+1),z,z+.36)
        for j in range(-10,10):
            a = j*.34
            yield slope('kawara',a,a+.34,z,z+.36,lambda x,z: grade(x,z)+5.16-.4*abs(x),.14)
    for s in (-1,1):
        x = 2.12*s
        yield slope('stringer',x-.2,x+.2,-57,-21,lambda x,z: grade(x,z)-.6,.4)
        for j in range(5):
            a,b = sorted((s*(.2+.72*j),s*(.34+.72*j)))
            yield slope('purlin',a,b,-57,-21,lambda x,z: grade(x,z)+5-.4*abs(x),.16)
    for i in range(11):
        z = -55.02+3.34*i
        y = grade(0,z)-.6
        yield slope('bearer',-2.5,2.5,z-.3,z+.3,lambda x,z: grade(x,z)-.96,.36)
        for x in (-2.12,2.12):
            # First bearer is bedded below grade.
            if i:
                yield 'ishi',block(x-.52,x+.52,0,.22,z-.52,z+.52)
                pier = block(x-.24,x+.24,.22,y-.36,z-.24,z+.24)
                high = pier.vertices[:,1] > .22
                pier.vertices[high,1] += (pier.vertices[high,2]-z)/2
                yield 'pier',pier
        for h in range(1,int(y-.36),3):
            yield 'brace',block(-1.88,1.88,h,h+.2,z-.1,z+.1)
    for i in range(10):
        z = -56.82+3.6*i
        y = grade(0,z)
        for s in (-1,1):
            x = s*2.12
            yield 'post',block(x-.14,x+.14,y+.09,y+3.4,z-.14,z+.14)
            a,b = sorted((0,s*3.4))
            yield slope('rafter',a,b,z-.14,z+.14,lambda x,z: grade(x,z)+4.76-.4*abs(x),.24)
            if i<9:
                yield slope('rail',x-.08,x+.08,z+.14,z+3.46,lambda x,z: grade(x,z)+1,.12)
            # Web head follows both roof pitches and the climb.
            web = block(min(0,s*.2),max(0,s*.2),y+3.7,y+4.76,z-.12,z+.12)
            top = web.vertices[:,1] > y+4
            web.vertices[top,1] += (web.vertices[top,2]-z)/2-.4*abs(web.vertices[top,0])
            yield 'king',web
        yield 'tie',block(-2.32,2.32,y+3.4,y+3.7,z-.14,z+.14)
    yield slope('ridge',-.14,.14,-57,-21,lambda x,z: grade(x,z)+5.3,.23)


def members():
    for role,m in kondo.members():
        if role!='approach':
            m.vertices[:,1] += 16.8
            yield role,m
    for i,(a,b) in enumerate([(-21,-17),(-17,-15),(-15,-12.8)]):
        yield 'ishi',block(-19,19,0,4*(i+1),a,b)
    yield 'ishi',block(-19,19,0,16.8,-12.8,15)
    yield from balcony()
    yield from ascent()
