"""Asuka court study: four-bay chūmon with a post dividing the two passages."""
import numpy as np
import trimesh
from . import garan, gojunoto, kondo
from .kigumi import block, sori


def column(foot, head):
    # A turned shaft, greatest diameter one third of the way up.
    t = np.linspace(0, 1, 25)
    radius = .42 + .12*np.sin(np.pi*t) - .18*t
    profile = np.vstack(([0,foot],np.column_stack((radius,foot+t*(head-foot))),[0,head]))
    return trimesh.creation.revolve(profile, sections=24).apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))


def cloud():
    """Through arm cut from one board. Three lobes under each rising tip."""
    u = np.linspace(-2.4,2.4,97)
    d = np.maximum(abs(u)-.6,0)
    lower = .3+.35*d-.13*np.sin(np.pi*d/.6)**2
    points = np.vstack((np.column_stack((u,lower)),np.column_stack((u,np.full_like(u,1.2)))))
    n = len(u)
    faces = [f for j in range(n-1) for f in ((j,j+1,j+n),(j+n,j+1,j+n+1))]
    arm = trimesh.creation.extrude_triangulation(points,np.array(faces),.44)
    arm.vertices[:] = arm.vertices[:,[2,1,0]]*[1,1,-1]-[.22,0,0]
    yield 'cloud', arm
    yield 'daito', block(-.55,.55,0,.3,-.55,.55)
    for s in (-1,1):
        yield 'ear', block(s*.385-.165,s*.385+.165,.3,.75,-.55,.55)
    for d in (-2,0,2):
        yield 'shoe', block(-.38,.38,1.2,1.45,d-.38,d+.38)
        for s in (-1,1):
            z = d+s*.31
            yield 'lip', block(-.38,.38,1.45,1.7,z-.07,z+.07)


def gate():
    axes = range(-12,13,6)
    for floor,head in ((.4,6),(8.5,13)):
        for z in (-3,3):
            for x in axes:
                if floor<1:
                    yield 'pad', block(x-.65,x+.65,0,.4,z-.65,z+.65)
                yield 'entasis', column(floor,head).apply_translation([x,0,z])
                for role,m in cloud():
                    yield role,m.apply_translation([x,head,z])
            for d in (z-2,z,z+2):
                yield 'keta', block(-13,13,head+1.45,head+2,d-.24,d+.24)
        for x in axes:
            yield 'tie', block(x-.2,x+.2,head+2,head+2.3,-5.3,5.3)
        for z in (-5,5):
            upper = floor>1
            t = 3/(7.55 if upper else 4)
            seat = (15.5 if upper else 8.02)+(5 if upper else 2.4)*(.48*t+.52*t*t)
            for x in axes:
                yield 'strut', block(x-.16,x+.16,head+2.3,seat-.3,z-.16,z+.16)
            yield 'purlin', block(-14,14,seat-.3,seat,z-.14,z+.14)
        if floor<1:
            for i in range(20):
                yield 'board', block(-12.8,12.8,8.3,8.5,-3.7+i*.37,-3.33+i*.37)
            yield from sori(17,8,4,2.4,8.2,10)
        else:
            for x in axes[1:-1]:
                yield 'king', block(x-.2,x+.2,15.3,20,-.2,.2)
            yield 'ridgebeam', block(-9.4,9.4,20,20.5,-.45,.45)
            yield from sori(17,8,7.55,5,15.68,16)
            yield 'ridge', block(-9.8,9.8,20.5,21.4,-.45,.45)
    for s in (-1,1):
        for x in axes[:-1]:
            yield 'paper', block(x+.48,x+5.52,8.5,12.8,s*3-.08,s*3+.08)
            for j in range(15):
                a = x+.55+.35*j
                yield 'renji', block(a,a+.08,8.5,12.8,s*3+.08,s*3+.16)
        for z in (-3,3):
            for i in range(18):
                x = s*(6.7+i*.26)
                yield 'pale', block(x-.065,x+.065,0,5.4,z-.08,z+.08)
            yield 'lintel', block(s*9-2.6,s*9+2.6,5.4,6,z-.13,z+.13)


def members():
    yield from garan.kairo()
    yield 'paving', block(-16,16,-.22,0,-42,-38)
    yield 'gravel', block(-38,38,-.22,0,-38,38)
    yield 'gravel', block(-16,16,-.22,0,-49,-42)
    yield from garan.place(gate(),0,-40)
    yield from garan.place(gojunoto.members(),-18,1,scale=.83)
    yield from garan.place(kondo.members(),16,6)
