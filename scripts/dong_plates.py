"""python -m scripts.dong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(kawara='375265', fringe='da8444', mast='a5542e', horn='d48542',
                  warp='efac45', weft='25968c', bead='ffbd33', crown='e29428',
                  hide='f7d996', stave='b13021', lattice='bc6532', band='ebac52',
                  rib='b87443', post='96452b', brace='cf7a42', ring='b03620')
    path = OUT/'dong.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.23,-1],[0,25,0],59,None),
             ('interior',[.54,.27,-1],[0,5,0],12,(2,-4)),
             ('section',[0,0,-1],[0,26,0],57,(2,0)),
             ('joinery',[.62,.78,-1],[-1.9,9.5,-1.9],4.4,None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i==1:
            return (y<9.96)|np.isin(roles,["board","ishi"])
        if i==2:
            return z>=0
        if i==3:
            keep = (y<10)&(x<0)&(z<0)&np.isin(roles,['mast','horn','warp','weft'])
            keep |= (roles=='warp')&(z<0)&(y<10)
            keep |= (roles=='weft')&(x<0)&(y<10)
            tri[keep&(roles=='weft'),:,1] += 1.12
            tri[keep&(roles=='warp'),:,1] += .46
            return keep
        return np.ones(len(tri),bool)
    compare('dong',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
