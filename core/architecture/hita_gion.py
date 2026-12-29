"""Hita Gion — imagined seven-mountain karakuri palace. Metres, Y up."""
from math import cos, pi
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock


def movement(angle, index=0, bore=.14):
    """Quarter-indexed hinoki eccentric, closed return bow and mortised guide."""
    phase = angle+index*pi/2
    cam = trimesh.creation.annulus(r_min=.2,r_max=.62,height=.38,sections=64)
    for p in cam.vertices:
        a,b,x = p
        if a*a+b*b < .1:
            scale = bore/max(abs(a),abs(b))
            p[:] = x,a*scale,b*scale
        else:
            p[:] = x,a+.24,b
    yield 'cam',cam.apply_transform(rotation_matrix(phase,[1,0,0]))
    # Gravity seats the upper face against the actual faceted rim.
    lift = max(cam.vertices[:,1])-.62
    bow = cut_stock([-.23,.23],[-.8,-.62,.62,.8],[-1,-.88,.88,1],
                    lambda i,j,k: j!=1 or k!=1)
    yield 'bow',bow.apply_translation([0,lift,0])
    yield 'slider',block(-.11,.11,.8+lift,2.46+lift,-.13,.13)
    yield 'guide',cut_stock([-.8,-.11,.11,.8],[1.3,1.7],[-.34,-.13,.13,.34],
                            lambda i,j,k: i!=1 or k!=1)


def bank(angle):
    yield 'shaft',block(-5.3,5.3,-.14,.14,-.14,.14).apply_transform(rotation_matrix(angle,[1,0,0]))
    for i in range(-2,3):
        for role,m in movement(angle,i):
            yield role,m.apply_translation([1.6*i,0,0])
        h = rim_lift(angle+i*pi/2)+2.46
        x = 1.6*i
        robe = block(x-.49,x+.49,h,h+1.04,-.36,.36)
        robe.vertices[:,0] -= .44*(robe.vertices[:,0]-x)*(robe.vertices[:,1]-h)
        yield 'jade' if i%2 else 'robe',robe
        yield 'mask',rod((x,h+1.04,0),(x,h+1.58,0),.29)
        yield 'ink',rod((x,h+1.58,0),(x,h+1.73,0),.46)
        yield 'gold',rod((x,h+1.73,0),(x,h+2,0),.12)
        for s in (-1,1):
            yield 'ink',block(x+s*.1-.04,x+s*.1+.04,h+1.32,h+1.39,.23,.31)
            yield 'sleeve',rod((x+s*.24,h+.83,0),(x+s*.68,h+.86+.38*s,0),.16)
    for s in (-1,1):
        x = 4.7*s
        yield 'bearing',cut_stock([x-.24,x+.24],[-1.6,-.2,.2,1.7],[-.42,-.2,.2,.42],
                                  lambda i,j,k: j!=1 or k!=1)
        yield 'guide',block(min(4*s,x-s*.24),max(4*s,x-s*.24),1.3,1.7,-.34,.34)


def rim_lift(phase):
    return .24*cos(phase)+.62*(cos(phase-round(phase*32/pi)*pi/32)-1)


def skirt(y,turn,r):
    # Swept hip panels, laid from outer drip edge toward the centre.
    for j in range(9):
        for k in range(32):
            tile = block(k/16-1,(k+1)/16-1,0,.15,j/9,(j+1)/9)
            u,h,t = tile.vertices.T
            h[:] += y+.48*abs(u)**3+1.45*t*t
            t[:] = 8-(8-r)*t
            u[:] *= t
            tile.invert()  # inward course parameter reverses the stock winding
            yield ('gold' if k in (0,31) else 'kawara'),tile.apply_transform(turn)


def tower(levels,angle):
    yield 'ishi',block(-8,8,-1,0,-8,8)
    for level in range(levels):
        y = 9*level
        for j in range(36):
            yield 'board',block(-6,6,y,y+.4,j/3-6,(j+1)/3-6)
        for role,m in bank(angle+level*.43):
            yield role,m.apply_translation([0,y+2,3.5])
        for side in range(4):
            turn = rotation_matrix(side*pi/2,[0,1,0])
            for x in (-5.6,-2.8,0,2.8,5.6):
                if side==0 and abs(x)<5: continue
                if x==5.6: continue
                yield 'hashira',block(x-.27,x+.27,y+.4,y+7.6,5.33,5.87).apply_transform(turn)
                for j in range(4):
                    w = .35+.14*j
                    yield 'bracket',block(x-w,x+w,y+7.6+.23*j,y+7.83+.23*j,5.6-w,5.6+w).apply_transform(turn)
            yield 'tie',block(-5.9,5.9,y+8.52,y+9,5.3,5.9).apply_transform(turn)
            for j in range(24):
                x = (j-11.5)*.46
                yield 'renji',block(x-.045,x+.045,y+.4,y+1.54,5.9,6.02).apply_transform(turn)
                if side and j%2==0:
                    yield 'paper',block(x-.22,x+.22,y+1.54,y+7.3,5.89,5.93).apply_transform(turn)
                if j%2==0:
                    yield 'cord',rod((x,y+6.55,6),(x,y+8.52,6),.025).apply_transform(turn)
                    yield 'lamp',rod((x,y+6.8,6),(x,y+7.77,6),.33).apply_transform(turn)
                yield 'rafter',rod((x,y+8.5,5.6),(1.42*x,y+7.43+.48*abs(x/5.6)**3,8),.12).apply_transform(turn)
            yield 'nuki',block(-6,6,y+1.54,y+1.72,5.83,6.08).apply_transform(turn)
            yield from skirt(y+7.55,turn,6)
    y = levels*9
    yield "board",block(-6,6,y,y+.4,-6,6)
    for x in (-4,4):
        for z in (-4,4):
            yield "hashira",block(x-.3,x+.3,y+.4,y+2.48,z-.3,z+.3)
    for side in range(4):
        yield from skirt(y+1.6,rotation_matrix(side*pi/2,[0,1,0]),.45)
    yield 'shinbashira',rod((0,y,0),(0,y+7,0),.46)
    for j in range(9):
        yield 'gold',rod((0,y+3+j*.4,0),(0,y+3.17+j*.4,0),1.45-.11*j)


def members():
    for i in range(-3,4):
        for role,m in tower(6-abs(i),i*.7):
            yield role,m.apply_translation([16*i,0,5*abs(i)])
