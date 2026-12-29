"""python -m scripts.savonia_terva_plates [--reload]"""
import sys
import numpy as np
from core.architecture.savonia_terva import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(capbeam='b74525',skid='169487',spline='ffbe35',leg='984827',
                  mast='a42f19',rib='cf6935',shake='455367',copper='43a696',
                  slat='c3663b',tyre='242436',tun='e49947',bung='fff2b3',tie='f6b55a')
    path = OUT/'savonia_terva.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.6,1],[0,7,42],181,None),
             ('interior',[.47,.6,1],[0,3,86],31,None),
             ('section',[.02,.04,1],[0,14,80],39,None),
             ('joinery',[.88,.72,1],[0,0,90],6.9,None)]
    x,y,z = tri.mean(1).T.copy()
    original = tri.copy()
    def filters(i):
        tri[:] = original
        if i==1:
            keep = (abs(x)<13.1)&(tri[:,:,2].max(1)>72)&(tri[:,:,1].min(1)<9)
            keep &= (x<10)|(tri[:,:,1].max(1)<=0)
            tri[keep,:,1] = np.minimum(tri[keep,:,1],9)
            tri[keep,:,2] = np.maximum(tri[keep,:,2],72)
            return keep
        if i==2:
            keep = (abs(x)<13.1)&(tri[:,:,2].max(1)>76.1)&(tri[:,:,2].min(1)<80.5)
            tri[keep,:,2] = np.clip(tri[keep,:,2],76.1,80.5)
            return keep
        if i==3:
            keep = (abs(x)<2)&(abs(z-90)<2)&np.isin(roles,['capbeam','leg','skid','spline'])
            tri[keep&(roles=='skid')] += [0,.82,0]
            tri[keep&(roles=='spline')] += [1.95,0,.1365]
            return keep
        return np.ones(len(x),bool)
    compare('savonia_terva',tri,rgb,views,filters)


if __name__=='__main__':
    main()
