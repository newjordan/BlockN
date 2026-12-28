"""Hội An inspired silk guild crossing. Conjectural fork crowns, metres Y up."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W


def crown():
    """Three leaves of a bridle pierced together; twin tapered tines slide along Z as one."""
    for role,a,b in [('fork',-.6,-.3),('tongue',-.3,.3),('fork',.3,.6)]:
        for x,w in [(-1.5,-.82),(-.48,.48),(.82,1.5)]:
            yield role,block(x,w,0,1,a,b)
        for x in (-.65,.65):
            for lower in (True,False):
                y = .31*_V + (0 if lower else .69)
                y += .1*(a+(b-a)*_W)*(1-_V if not lower else -_V)
                yield 'lip',solid(np.column_stack((x-.17+.34*_U,y,a+(b-a)*_W)))
    for x in (-.65,.65):
        z = 1.7*_W-.85
        yield 'tine',solid(np.column_stack((x-.17+.34*_U,.31+.38*_V+.1*z*(2*_V-1),z)))
    yield 'bow',block(-.98,.98,.225,.775,.85,1.08)


def rib():
    yield from crown()
    for s in (-1,1):
        for i in range(7):
            x = s*(1.5+1.5*(i+(_U if s>0 else 1-_U)))
            y = -5*((abs(x)-1.5)/10.5)**2
            yield 'arch',solid(np.column_stack((x,y+_V,1.2*_W-.6)))
            # Web posts bear on the chord facet, not the ideal parabola.
            a,b = sorted([s*(2.05+1.5*i),s*(2.45+1.5*i)])
            u = a+(b-a)*_U
            bottom = 1-5*(i*i+(2*i+1)*((abs(u)-1.5)/1.5-i))/49
            yield 'web',solid(np.column_stack((u,bottom+(2-bottom)*_V,.5*_W-.25)))
    yield 'spine',block(-.25,.25,1,2,-.25,.25)
    yield 'chord',block(-12,12,2,2.5,-.38,.38)


def canopy(length,width,h,rise):
    for i in range(length*3):
        x = (i+_U)/3-length/2
        for j in range(width*6):
            z = (j+_W)/3-width
            y = h+rise*(1-abs(z)/width)**2+1.8*(2*x/length)**8
            yield 'kawara',solid(np.column_stack((x,y+.17*_V,z)))
        for s in (-1,1):
            z0 = s*width
            yield 'trim',solid(np.column_stack((x,h+1.8*(2*x/length)**8+.24*_V,z0-.1+.2*_W)))
        yield 'ridge',solid(np.column_stack((x,h+rise+1.8*(2*x/length)**8+.5*_V,.4*_W-.2)))
    for i in range(1,length):
        x = i-length/2+.16*(_U-.5)
        for j in range(-width,width):
            z = j+_W
            y = h+rise*(1-abs(z)/width)**2+1.8*(2*x/length)**8
            yield 'rafter',solid(np.column_stack((x,y-.24*(1-_V),z)))


def gallery(length,width,h,rise):
    for s in (-1,1):
        z = s*(width-2)
        for i in range(length-3):
            x = i-length/2+2
            if i%4==0:
                yield 'post',block(x-.24,x+.24,0,h-.6,z-.24,z+.24)
                yield 'beam',block(x-.24,x+.24,h-.6,h-.24,-width+1,width-1) if s>0 else block(x-.2,x+.2,h-.24,h+rise-.55,-.2,.2)
                for a in (-1,1):
                    u = a*(_U if a>0 else 1-_U)
                    yield 'brace',solid(np.column_stack((x+1.3*u,h-2+abs(u)+.38*_V,z-.14+.28*_W)))
            elif i%4==2:
                yield 'cord',block(x-.04,x+.04,h-1.3,h-.6,z-.04,z+.04)
                for k,r in enumerate([.23,.39,.46,.46,.39,.23]):
                    y = h-2.5+k*.2
                    yield 'silk' if k not in (0,5) else 'trim',block(x-r,x+r,y,y+.2,z-r,z+r)
            if i<length-4:
                for j in range(4):
                    a = x+j*.25
                    yield 'rail',block(a,a+.08,0,1.2,z-.07,z+.07)
        yield 'nuki',block(2-length/2,length/2-2,1.2,1.38,z-.14,z+.14)
        yield 'nuki',block(1-length/2,length/2-1,h-.82,h-.6,z-.25,z+.25)
    yield 'purlin',block(1-length/2,length/2-1,h+rise-.55,h+rise-.24,-.2,.2)
    yield from canopy(length,width,h,rise)


def members():
    for x in (-24,0,24):
        for z in (-4,-1.4,1.4,4):
            for role,m in rib():
                yield role,m.apply_translation([x,5,z])
    for x in (-36,-12,12,36):
        for z in (-4,-1.4,1.4,4):
            yield 'pile',block(x-.68,x+.68,-5,-.5,z-.68,z+.68)
        for d in (-1,1):
            u = .75*(_U if d>0 else _U-1)
            yield 'shoe',solid(np.column_stack((x+u,-.5+(.5+abs(u)*5*13/49/1.5)*_V,-5+10*_W)))
    for i in range(288):
        yield 'board',block(i/4-36,i/4-35.75,7.5,7.8,-5,5)
    for role,m in gallery(76,6,5,3):
        yield role,m.apply_translation([0,7.8,0])
    for s in (-1,1):
        x = s*49
        yield 'quay',block(x-13,x+13,-5,7.5,-28,28)
        for j in range(224):
            yield 'board',block(x-13,x+13,7.5,7.8,j/4-28,j/4-27.75)
        for z in (-14,14):
            for role,m in gallery(24,10,8,5):
                yield role,m.apply_translation([x,7.8,z])
            for a in (-8,-4,4,8):
                for b in (-4,4):
                    yield 'stall',block(x+a-1.6,x+a+1.6,7.8,8.9,z+b-.7,z+b+.7)
                    for k in range(10):
                        yield ('silk','jade','trim')[k%3],block(x+a-1.5+k*.3,x+a-1.22+k*.3,8.9,9.2,z+b-.64,z+b+.64)
