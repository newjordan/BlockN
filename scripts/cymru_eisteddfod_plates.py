"""python -m scripts.cymru_eisteddfod_plates [--reload]"""
import sys
import numpy as np
from core.architecture.cymru_eisteddfod import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(saddle='168480',head='bf582d',wedge='ffbc16',blade='b56433',
                  string='ffbe32',slate='374b62',stripe='487b80',bench='ce6b30',
                  stage='e2ab54',tier='965334',rake='cc3922',ridge='dc8f23')
    path = OUT/'cymru_eisteddfod.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.47,1],[0,14,0],171,None),
             ('interior',[.47,.48,1],[0,17,-21],48,None),
             ('section',[.08,.03,1],[0,17,0],39,None),
             ('joinery',[.55,.54,1],[0,32.4,0],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    depth = tri[:,:,2].copy()
    def filters(i):
        tri[:,:,2] = depth
        if i in (1,2):
            a,b = (-34,-9) if i==1 else (2,6)
            within = (tri[:,:,2].min(1)<b)&(tri[:,:,2].max(1)>a)
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            keep = within&(np.abs(tri[:,:,0]).max(1)<14)&~((abs(x)>12)&(y<6)&np.isin(roles,["post","slate","beam"]))
            if i==1:
                keep &= ~np.isin(roles,['stripe','slate','rafter','rail'])
            return keep
        if i==3:
            keep = (abs(x)<2)&(abs(z)<1)&np.isin(roles,['saddle','wedge','head'])
            tri[keep&(roles=='head')] -= [0,1.4,0]
            tri[keep&(roles=='wedge'),:,2] += 1.75*np.sign(x[keep&(roles=='wedge'),None])
            return keep
        return np.ones(len(x),bool)
    compare(path.stem,tri,rgb,views,filters)


if __name__=='__main__':
    main()
