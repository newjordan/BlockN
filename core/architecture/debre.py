"""Gondar painted church study after Debre Berhan Selassie. Invented tie cuts, Y up."""
from .kigumi import block
from .garan import place
from .woolhall import cut_stock


def bond(reverse=False):
    """Two wall plates threaded on a headed timber and shut with a vertical cotter."""
    for z in (-.45,.45):
        yield 'runner',cut_stock([-1.5,-.16,.16,1.5],[0,.14,.46,.6],
                                 [z-.15,z+.15],lambda i,j,k: (i,j)!=(1,1))
    rod = cut_stock([-.27,-.16,-.07,.07,.16,.27],[.03,.14,.46,.57],
                    [-.9,-.6,.6,.76,.98],lambda i,j,k: k==0 or
                    (j==1 and 1<=i<=3 and not (i==2 and k==2)))
    key = block(-.07,.07,-.1,.7,.6,.76)
    yield from place([('head',rod),('cotter',key)],0,0,2*int(reverse))


def wall(n):
    for i in range(-n,n+1):
        for j in range(5):
            if i==0 and j<2:
                continue
            y = 1+3*j
            for role,m in bond((i+j)%2):
                yield role,m.apply_translation((3*i,y,0))
            yield 'heart',block(3*i-1.5,3*i-.16,y,y+.6,-.3,.3)
            yield 'heart',block(3*i+.16,3*i+1.5,y,y+.6,-.3,.3)
            if j==4:
                continue
            if j==3 and i%2==0:
                for k in range(-4,5):
                    yield 'screen',block(3*i+.32*k-.06,3*i+.32*k+.06,y+.6,y+3,-.12,.12)
            else:
                for k in range(6):
                    yield 'daub',block(3*i-1.5,3*i+1.5,y+.6+.4*k,y+.995+.4*k,-.56,.56)


def mantle(a,b,run,base,pitch,rows):
    """Constant pitch on four planes; converge hip seams by scaling each course."""
    for turn in range(4):
        w,d = (a,b) if turn%2==0 else (b,a)
        def face():
            for j in range(rows):
                u = run*j/rows
                v = run*(j+1)/rows
                count = round((w-u)*4)
                for i in range(count):
                    m = block(2*i/count-1,2*(i+1)/count-1,base,base+.18,u,v)
                    x,y,z = m.vertices.T
                    x *= w-z
                    y += pitch*z
                    z -= d
                    yield 'reed' if (i+3*j)%7 else 'straw',m
            for i in range(-int(w)+1,int(w)):
                m = block(i-.09,i+.09,base-.28,base,0,run)
                x,y,z = m.vertices.T
                x *= 1-z/w
                y += pitch*z
                z -= d
                yield 'rib',m
        yield from place(face(),0,0,turn)


def icon():
    yield 'indigo',block(-.99,.99,14.87,15,-.99,.99)
    yield 'halo',block(-.54,.54,14.83,14.87,-.62,.62)
    yield 'ochre',block(-.43,.43,14.8,14.83,-.49,.49)
    yield 'red',block(-.19,.19,14.76,14.8,-.33,-.25)
    for s in (-1,1):
        yield 'ivory',block(s*.22-.16,s*.22+.16,14.77,14.8,.01,.19)
        yield 'ink',block(s*.22-.07,s*.22+.07,14.74,14.77,.02,.18)
        for j in range(5):
            z = -.54+.23*j
            wing = block(.54,.95,14.84,14.87,z,z+.18)
            x,_,v = wing.vertices.T
            v += .6*(x-.54)
            if s<0:
                x -= 1.49
                v -= 1.2*(x+.745)
            yield ('red','halo')[j%2],wing


def members():
    yield 'apron',block(-37,37,0,1,-19,19)
    for turn in range(4):
        n,d = (9,12) if turn%2==0 else (3,30)
        yield from place(place(wall(n),0,-d),0,0,turn)
        for i in range(-n,n+1):
            yield from place([('column',block(3*i-.24,3*i+.24,1,6.5,-d-5.24,-d-4.76))],0,0,turn)
        w = 35 if n==9 else 17
        yield from place([("ledger",block(-w+5.6,w-5.6,8.5,8.98,-d-1,-d-.56))],0,0,turn)
        yield from place([('beam',block(-w,w,6.5,7,-d-5.24,-d-4.76))],0,0,turn)
    for s in (-1,1):
        for t in (-1,1):
            yield 'tower',block(29.25*s- .75,29.25*s+.75,1,13.6,11.25*t-.75,11.25*t+.75)
            yield 'column',block(35*s-.24,35*s+.24,1,6.5,17*t-.24,17*t+.24)
        for x in range(-28,29,4):
            yield 'mast',block(x-.27,x+.27,1,13.9,6*s-.27,6*s+.27)
        yield 'beam',block(-29,29,13.9,14.4,6*s-.28,6*s+.28)
        yield 'plate',block(-30,30,13.6,14.4,12*s-.36,12*s+.36)
        yield "plate",block(30*s-.36,30*s+.36,13.6,15, -11.64,11.64)
    for x in range(-28,29,2):
        yield 'tie',block(x-.17,x+.17,14.4,15,-12.5,12.5)
    for x in range(-27,28,2):
        for z in range(-9,10,2):
            yield from place(icon(),x,z)
    yield from mantle(36,18,5.4,6.83,.45,18)
    yield from mantle(31,13,12.75,14.48,.8,52)
    yield 'ridge',block(-18.25,18.25,24.64,25.1,-.25,.25)
    for x in (-17,0,17):
        yield 'halo',block(x-.22,x+.22,25.1,28,-.22,.22)
        for s in (-1,1):
            yield 'halo',block(x+.66*s-.44,x+.66*s+.44,26.7,27.14,-.22,.22)
