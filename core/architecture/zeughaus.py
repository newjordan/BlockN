"""Eltz Zeughaus: mail curtains and treadwheel above a three-lane proof cellar."""
from collections import Counter
from math import pi, sin, cos
from .historic import sector_mesh
from .muenzhaus import masonry, AXIS, SIDES
from .schatz import Z


def armoury(c,X,Y,N,roof):
    wall,floor,block = masonry(c,X,Y,N,'zeughaus')
    for i in range(6):
        wall(194,Z+i-2.5,32,1,0,12,[(j*8-12,3.2,0,8,.55,f'ford:{i}:{j}') for j in range(4)],role='curtain')
    floor(194,Z,32,6,12,12.4)
    for s in SIDES:
        for x in (184,204):
            wall(x,Z+s*2.7,12,.6,12.4,13.55,role='dress')
            for j in range(6):
                wall(x-5+2*j,Z+s*2.7,1,.6,13.55,14.4,role='tower')
        wall(194,Z+s*2.65,8,.7,12.4,23,[(j*2,.32,15,17,.32,f'loop:{s}:{j}') for j in (-1,0,1)])
        wall(194+s*3.5,Z,1,4.6,12.4,23,[(0,1.55,12.4,16,.5,f'gate:{s}')],'z')
    floor(194,Z,8,6,23,23.4)
    roof(190,198,-AXIS-Z-3,-AXIS-Z+3,14.6,24,hip=.42)
    # Buttressed rock podium; the lower gallery is entered from either flank.
    for i in range(24):
        wall(226,Z+i-11.5,32,1,0,4.8,[(8*j-12,2.65,0,1.5,.48,f'rock:{i}:{j}') for j in range(4)],role='crag')
    floor(226,Z,32,24,4.8,5.2)
    floor(226,Z,32,24,12,12.4,[(219.6,232.4,Z+s*9-1,Z+s*9+1) for s in SIDES]+[(225,229,Z+1.6,Z+3.6)])
    for s in SIDES:
        wall(226,Z+6*s,30,1,5.2,12,[(j*11,1.55,5.2,8,.48,f'cross:{s}:{j}') for j in SIDES])
        wall(226,Z+11.5*s,30,1,5.2,27,[(4*j-14,.95,h,h+2.5,.46,f'light:{s}:{j}:{h}') for h in (6,14,21) for j in range(8)])
        door=[(0,1.6,12.4,16,.48,'portal')] if s<0 else [(0,1.6,12.4,16,.48,'mint_exit')]
        wall(226+s*15.5,Z,1,24,5.2,27,door+[(4*j,1,20,23,.5,f'eye:{s}:{j}') for j in range(-2,3)],'z')
        z=Z+s*9
        for i in range(40):
            t=12.4-.18*i
            block('stair',219.76+i*.32,z,.32,2,t-.18,t,proof=('step',s,i))
        for d in SIDES:
            wall(226,z+1.2*d,12.8,.4,5.2,12,role='curtain')
            wall(226,z+1.2*d,12.8,.4,12.4,13.45,role='dress')
        # Hanging hauberks: alternate the lean of successive rows of rings.
        z=Z+6*s
        wall(226,z,30,1,12.4,27,[(5*j-12.5,1.96,12.4,21,.46,f'arc:{s}:{j}') for j in range(6)])
        for j in range(1,5):
            x=213.5+5*j
            block('framing',x,z,4,.24,18.8,19,proof=('rod',s,j))
            for k in range(12):
                angle=(-1)**k*.59
                for i in range(9 if k<3 else 7):
                    u0=x+.32*(i-(4 if k<3 else 3))+.15*(k%2)
                    mesh=sector_mesh(0,0,.145,.196,0,2*pi,-.033,.033,segments=12)
                    u,v,w=mesh.vertices.T.copy()
                    mesh.vertices[:]=list(zip(X(u0+u*cos(angle)-v*sin(angle)),Y(9.89-.25*k+w),N(-AXIS-z-u*sin(angle)-v*cos(angle))))
                    c.mesh('press_iron' if k%3 else 'pinnacle',mesh,proof=('link',s,j,k,i))
    roof(210,242,-AXIS-Z-12,-AXIS-Z+12,18.2,32,hip=.19)
    # Two open rims share 40 footboards. The smaller winding drum projects
    # beyond the bearing pier so its tangent clears the spindle and floor.
    for z in (-1.25,1.25,4):
        wall(226,Z+z,1,.6,12.4,21,role='dress')
    block('casement',226,Z+1.4,.6,6,20.7,21.3,proof='shaft')
    for j in range(40):
        a=j*pi/20
        parts=[('board',3.6,3.78,-.94,.94,a,a+.10),('drum',.28,1,2,3.3,a,a+pi/20)]
        for s in SIDES:
            parts.append((f'rim{s}',3.38,3.85,.83*s-.1,.83*s+.1,a,a+pi/20))
            if not j%5:
                parts.append((f'spoke{s}',.27,3.4,.83*s-.1,.83*s+.1,a-.05,a+.05))
        for name,r,R,b,t,start,end in parts:
            mesh=sector_mesh(0,0,r,R,start,end,b,t)
            u,v,w=mesh.vertices.T.copy()
            mesh.vertices[:]=list(zip(X(226+u),Y(12.2+w),N(-AXIS-Z-v)))
            c.mesh({'board':'dress','drum':'press_iron'}.get(name,'framing'),mesh,proof=(name,j))
    block('pinnacle',227,Z+2.6,.12,.12,9,21,proof='rope')
    block('framing',227,Z+2.6,2,1.6,8.7,9,proof='cradle')
    for lane in (-1,0,1):
        z=Z+lane*3.6
        wall(239,z,.6,1,5.2,7.2,axis='z',role='dress')
        for j in range(5):
            mesh=sector_mesh(0,0,j*.18+.001,(j+1)*.18,0,2*pi,-.1,.1,segments=32)
            u,v,w=mesh.vertices.T.copy()
            mesh.vertices[:]=list(zip(X(238.6-v),Y(w-1.6),N(-AXIS-z-u)))
            c.mesh('framing' if not j%2 else 'dress',mesh,proof=('bull',lane,j))


def mark(p):
    a=p.parameters
    return ('key',a['opening_id']) if a.get('zeughaus') and a.get('keystone') else a.get('proof')


def intact(parts):
    keys=['portal','mint_exit']+[f'{name}:{i}:{j}' for name,n in [('rock',24),('ford',6)] for i in range(n) for j in range(4)]
    expected=Counter(['shaft','rope','cradle'])
    for s in SIDES:
        keys.extend([f'gate:{s}']+[f'loop:{s}:{j}' for j in (-1,0,1)]+[f'cross:{s}:{j}' for j in SIDES])
        keys.extend(f'light:{s}:{j}:{h}' for h in (6,14,21) for j in range(8))
        keys.extend(f'eye:{s}:{j}' for j in range(-2,3))
        keys.extend(f'arc:{s}:{j}' for j in range(6))
        expected.update(('step',s,i) for i in range(40))
        for j in range(1,5):
            expected['rod',s,j]+=1
            expected.update(('link',s,j,k,i) for k in range(12) for i in range(9 if k<3 else 7))
    expected.update(('bull',lane,j) for lane in (-1,0,1) for j in range(5))
    expected.update(('key',key) for key in keys)
    for kind in ('board','drum','rim1','rim-1','spoke1','spoke-1'):
        expected.update((kind,j) for j in range(0,40,5 if kind.startswith('spoke') else 1))
    return Counter(t for p in parts if (t:=mark(p)))==expected


def route():
    z=AXIS+Z
    for i in range(80):
        yield 175.5+i*.5,z,12.4
    for s in SIDES:
        for i in range(19):
            yield 214,z+s*.5*i,12.4
            yield 237,z+s*.5*i,5.2
        for i in range(12):
            yield 214+.48*i,z+s*9,12.4
            yield 237-.4*i,z+s*9,5.2
        for i in range(40):
            yield 219.76+i*.32,z+s*9,12.4-.18*i
        for i in range(49):
            yield 214+.5*i,z+s*4.7,12.4
    for j in (-1,0,1):
        for i in range(49):
            yield 237-.5*i,z+j*3.6,5.2
