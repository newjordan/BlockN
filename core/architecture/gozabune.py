"""Gozabune ceremonial barge between two open viewing pavilions. Y up, metres."""
import numpy as np
from .garan import place
from .kigumi import block, solid, sori, tokyo, _U, _V, _W


def chine():
    """Long splayed butt, six to one over the depth, along the flat bottom edge."""
    for i in range(4):
        a = -14 if not i else -14+7*i+1.8*(_V-.5)
        b = 14 if i==3 else -7+7*i+1.8*(_V-.5)
        yield 'chine', solid(np.column_stack((a+(b-a)*_U,.3*_V,-3+.35*_W)))


def port(draw=0):
    """An oar in a raked port. Lift the tapered cross key before sliding inboard."""
    def rake(mesh):
        mesh.vertices[:,1] += 3.64+.4*(mesh.vertices[:,2]+5)
        return mesh
    for a,b in [(-.7,-.13),(.13,.7)]:
        yield 'cheek', rake(block(a,b,-.38,.38,-5.2,-4.8))
    for a,b in [(-.38,-.15),(.15,.38)]:
        yield 'lip', rake(block(-.13,.13,a,b,-5.2,-4.8))
    # Through slot narrows towards the blade-side toe of the key.
    for a,b in [(-.13,-.055),(.055,.13)]:
        yield 'loom', rake(block(a,b,-.15,.15,-9+draw,-3.4+draw))
    for a,b in [(-9,-5.32-.06*_V),(-5.2,-3.4)]:
        yield 'loom', rake(solid(np.column_stack((-.055+.11*_U,-.15+.3*_V,a+(b-a)*_W+draw))))
    yield 'blade', rake(solid(np.column_stack(((_U-.5)*(.58-.32*_W),.16*(_V-.5),-11+2*_W+draw))))
    if not draw:
        yield 'cotter', rake(solid(np.column_stack((-.055+.11*_U,_V-.5,-5.2-(.05+.2*_V)*(1-_W)))))


def hull():
    def offsets(x):
        t = np.maximum(abs(x)-14,0)/10
        return 1-.92*t*t, 2*t*t
    for i in range(-24,24):
        x = i+_U
        w,h = offsets(x)
        for j in range(10):
            yield 'board', solid(np.column_stack((x,3+h+.18*_V,w*(-5+j+_W))))
        yield 'sole', solid(np.column_stack((x,h-.2+.2*_V,3*w*(2*_W-1))))
        for side in (-1,1):
            for j in range(12):
                t = (j+_V)/12
                yield 'gold' if j in (3,11) else 'strake', solid(np.column_stack((
                    x,h+3*t,w*(side*(3+2*t)+.16*(_W-(side+1)/2)))))
            if abs(i+.5)>14:
                yield 'wale', solid(np.column_stack((x,h+3.18+.8*_V,w*(5*side+.4*(_W-.5)))))
        if i%2==0:
            yield 'beam', solid(np.column_stack((i+.2*_U,2.7+.3*_V+offsets(i+.2*_U)[1],
                offsets(i+.2*_U)[0]*4.65*(2*_W-1))))
    for turn in (0,2):
        yield from place(chine(),0,0,turn)
        for i in range(20):
            yield from place(port(),1.4*i-13.3,0,turn)
            u = 1.4*i-14
            yield from place([("seat",solid(np.column_stack((u+1.4*_U,3.18+.16*_W*_V+.01*(_V-1),-5.2+.4*_W))))],0,0,turn)
        yield from place([('stem',block(24,24.25,1.8,6,-.45,.45))],0,0,turn)
        for j in range(9):
            yield from place([('gold',solid(np.column_stack((24+.25*(j+_V)+.25*_U,
                5.7+.42*(j+_V),(.5+.08*j)*(_W-.5)))))],0,0,turn)


def roof(a,b,y,rise,rows):
    yield from sori(a,b,b-.2,rise,y,rows)
    yield 'ridge', block(b-a-.5,a-b+.5,y+rise-.2,y+rise+.4,-.25,.25)


def palace():
    for level in range(2):
        a,b,y = 10-4*level,3-level,3.18+4*level
        for s in (-1,1):
            z = s*b
            for x in range(-a,a+1,2):
                yield 'nuki', block(x-.14,x+.14,y,y+2.8,z-.14,z+.14)
                yield from tokyo(x,y+2.8,z,s)
                if x<a:
                    yield 'plaster', block(x+.14,x+1.86,y,y+1,z-.08,z+.08)
                    for k in range(9):
                        u = x+.16+.19*k
                        yield 'gold', block(u,u+.06,y+1,y+2.8,z-.05,z+.05)
            yield 'gold', block(-a-.5,a+.5,y+3.44,y+3.8,z-.18,z+.18)
            yield 'nuki', block(s*a-.14,s*a+.14,y+2.45,y+2.8,-b,b)
        if not level:
            for i in range(-10,10):
                yield 'board', block(i,i+1,y+3.8,y+4,-3,3)
            yield from sori(11,4,1.85,.85,y+3.85,6)
        else:
            for x in range(-6,7,2):
                yield "tie", block(x-.12,x+.12,y+2.8,y+3.1,-2,2)
                yield "king", block(x-.1,x+.1,y+3.1,y+6.35,-.1,.1)
            for s in (-1,1):
                yield "plate", block(-6.1,6.1,y+3.8,y+4.34,2*s-.14,2*s+.14)
            yield from roof(7,3,y+3.85,2.7,10)


def gallery():
    for i in range(-28,28):
        for j in range(-4,4):
            yield 'board', block(i,i+1,2,2.25,j,j+1)
    for s in (-1,1):
        z = s*3
        for x in range(-28,29,4):
            yield 'ishi', block(x-.7,x+.7,-1,0,z-.7,z+.7)
            yield 'pile', block(x-.36,x+.36,0,2,z-.36,z+.36)
            yield 'nuki', block(x-.32,x+.32,2.25,9,z-.32,z+.32)
            yield from tokyo(x,9,z,s)
            if x<28:
                for j in range(10):
                    u = x+.4*j
                    yield 'baluster', block(u,u+.11,2.25,3.35,z-.06,z+.06)
        yield 'gold', block(-28,28,3.35,3.48,z-.1,z+.1)
        yield 'plate', block(-30,30,9.64,10,z-.32,z+.32)
        yield "purlin", block(-28.4,28.4,10,11.06,z-.25,z+.25)
    for x in range(-28,29,4):
        yield 'tie', block(x-.3,x+.3,8.4,9,-2.68,2.68)
        yield 'king', block(x-.23,x+.23,9,14,-.23,.23)
    yield from roof(30,5,10,4.2,16)


def members():
    yield from hull()
    yield from palace()
    for z in (-17,17):
        yield from place(gallery(),0,z)
