"""python -m scripts.thubon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.thubon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(quay='918575',arch='ac4224',web='d28240',column='ae3021',trim='edac42',
                  silk='ff5525',rail='ab3020',screen='efb558',drift='ffc637',tail='b83219',
                  jaw='dd9443',heel='a6562a',sole='663632',mast='d69532')
    path = OUT/'thubon.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.64,-1],[5,9,0],143,None),
             ('interior',[.52,.29,-1],[30,7,2],42,None),
             ('section',[0,0,-1],[15,22,0],70,None),
             ('joinery',[.48,.46,-1],[13,0,-4],4.8,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i in (1,2):
            tri[:] = stock
            a,b = (-.12,6) if i==1 else (-.15,5.5)
            keep = (tri[:,:,2].max(1)>a)&(tri[:,:,2].min(1)<b)
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            return keep & ((x>=12)&(x<=48)&(roles!="quay")&(y<17.5) if i==1 else True)
        if i==3:
            tri[:] = stock
            keep = (abs(x-13)<1)&(abs(z+4)<.6)&np.isin(roles,['heel','tail','jaw','sole','drift'])
            for role,dy in [('heel',.6),('sole',-.5)]:
                tri[roles==role,:,1] += dy
            for role,d in [('tail',.21),('jaw',.62)]:
                mask = roles==role
                tri[mask,:,0] += d*np.sign(x[mask,None]-13)
            tri[roles=='drift',:,2] -= 1.1
            return keep
        return np.ones(len(tri),bool)
    compare('thubon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
