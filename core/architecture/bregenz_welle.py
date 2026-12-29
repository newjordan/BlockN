"""Bregenz Welle: speculative lake opera, five telescoping larch shells. Y up."""
from math import pi, sin, cos
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


PITCH = .8*sin(pi/64)  # one flat of the wheel


def bogie(z, step, radius=.4):
    """Square dead axle in fork mortise, round journals and removable end buttons."""
    yield 'blade', cut_stock([-.15,.15],[.28,.48,.72,1.4],[z-.32,z-.12,z+.12,z+.32],
                             lambda i,j,k: (j,k)!=(1,1))
    yield 'axle', block(-.15,.15,.48,.72,z-.12,z+.12)
    for s in (-1,1):
        def span(a,b):
            return [(s*x,.6,z) for x in (a,b)]
        yield 'journal',rod(*span(.15,.47),.1)
        wheel = trimesh.creation.annulus(.102,radius,segment=span(.15,.47),sections=64)
        yield 'wheel',wheel.apply_transform(rotation_matrix((1-2*step)*pi/64,(1,0,0),(0,.6,z)))
        yield 'button',rod(*span(.47,.54),.17)


def race(step):
    if not isinstance(step,int) or not 0<=step<=256:
        raise ValueError('outside indexed stroke')
    yield 'race',cut_stock([-.8,-.6,-.2,.2,.6,.8],[0,.6-.4*cos(pi/64),1.04,1.24],[-10,14],
                           lambda i,j,k: not j or i in (0,4) or j==2 and i!=2)
    for z in (-10,13.8):
        yield 'stop',block(-.6,.6,.6-.4*cos(pi/64),1.04,z,z+.2)
    for i in range(7):
        yield from bogie(1+2*i-step*PITCH,step)


def shell(level, moving, step):
    w = 9 if moving else 11
    front = -step*PITCH if moving else 0
    bays = 7 if moving else 8
    top = 10+level*2+(0 if moving else 3)
    rise = 8+3*level+(0 if moving else 1)
    def roof(x,z):
        return top+rise*(1-(x/w)**2)+.18*(front-z)
    for s in (-1,1):
        x = s*w
        if moving:
            yield from place(race(step),x,0)
        else:
            yield 'plinth',block(x-.62,x+.62,0,1.4,0,16)
        yield 'sill',block(x-.44,x+.44,1.4,2,front,front+2*bays)
        for i in range(bays):
            z = front+2*i+1
            yield 'post',block(x-.29,x+.29,2,roof(w,z),z-.29,z+.29)
            if i:
                for j in range(4):
                    a,b = 2+j*1.08,3.08+j*1.08
                    yield 'web',rod((x,a,z-2),(x,b,z),.09)
                    yield 'web',rod((x+s*.21,b,z-2),(x+s*.21,a,z),.09)
        yield 'eave',rod((x,top,front),(x,roof(w,front+2*bays),front+2*bays),.26)
    # Four longitudinal chords per strip; transverse diaphragms and Warren webs.
    for i in range(-16,17):
        x = w*i/16
        for h in (0,1):
            yield 'chord',rod((x,roof(x,front)+h,front),
                              (x,roof(x,front+2*bays)+h,front+2*bays),.115)
        for j in range(bays):
            z = front+2*j
            y = roof(x,z)
            yield 'web',rod((x,y,z),(x,y+.82,z+1),.066)
            yield 'web',rod((x,y+.82,z+1),(x,y-.36,z+2),.066)
            if i==16:
                continue
            b = w*(i+1)/16
            for h in (0,1):
                yield 'rib',rod((x,y+h-.18,z+1),(b,roof(b,z+1)+h,z+1),.14)
            yield 'diagonal',rod((x,y-.18,z+1),(b,roof(b,z+1)+1,z+1),.08)
            for k in range(4):
                color = 'gold' if not j and not k or i%8==0 else ('jade' if moving else 'blue')
                yield slope(color,x,b,z+k/2,z+(k+1)/2,lambda u,v:roof(u,v)+1.14,.09)
    lip = front if moving else 16
    for i in range(-15,16):
        x = w*i/16
        length = (roof(x,front)-top)*.45*(.65+.35*sin(i*pi/4))+.3
        yield 'pipe',rod((x,roof(x,lip)-length,lip),(x,roof(x,lip),lip),.115)


def theatre(level,step):
    for moving in (False,True):
        yield from shell(level,moving,step)
    for i in range(128):
        yield 'board',block(-12,12,-.4,0,-16+i/4,-16+(i+1)/4)
    for x in range(-11,12,2):
        for z in range(-15,16,2):
            yield 'pile',rod((x,-4,z),(x,-.4,z),.32)
    for j in range(20):
        z = -17-j
        y = j*.34
        yield 'bank',block(-12,12,-2,y,z,z+1)
        for i in range(-14,15):
            if i%7==0:
                continue
            x = .78*i
            yield 'seat',block(x-.29,x+.29,y,y+.44,z+.24,z+.78)
            yield 'back',block(x-.29,x+.29,y+.44,y+.98,z+.24,z+.33)


def members():
    yield 'lake',block(-75,75,-2.5,-2,-40,28)
    for i in range(-2,3):
        yield from place(theatre(2-abs(i),256-96*abs(i)),24*i,0)
