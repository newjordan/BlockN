"""python -m scripts.galicia_plates [--reload]"""
import sys
import numpy as np
from core.architecture.galicia import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='efad45',jade='438d8c',copper='269087',kawara='305570',rib='cd6436',
                  lower='994519',upper='984015',key='ffbe33',cheek='469197',tongue='ef7643',
                  band='efcc85',halo='e8b34c',post='663028',plate='be4622')
    path = OUT/'galicia.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.57,-1],[0,11,0],88,None),
             ('interior',[.26,-.52,-1],[0,21,6],46,None),
             ('section',[0,0,-1],[0,20,0],55,None),
             ('joinery',[.65,.53,-1],[4.5,29,0],4.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-.01)&(np.hypot(x,z)<25)
        if i==2:
            return (z>-.5)&(np.hypot(x,z)<25)
        if i==3:
            keep = (x>3.6)&(abs(z)<x*np.tan(np.pi/24))&np.isin(roles,['lower','upper','cheek','key','tongue'])&(y>27)
            tri[roles=='lower',:,1] -= .55
            tri[roles=='upper',:,1] += .65
            tri[roles=='key',:,0] -= 1.1
            mask = roles=='cheek'
            tri[mask,:,2] += np.sign(z[mask,None])*.6
            return keep
        return np.ones(len(tri),bool)
    compare('galicia',tri,rgb,views,filters)


if __name__=='__main__':
    main()
