"""python -m scripts.funeiri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.funeiri import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(dog='e44b25',saddle='ffc63c',pad='efb375',fence='247f89',sea='307688',
                  bench='afa28a',quay='c9b897',floor='847767',stoplog='97502f',jamb='372d29',
                  cheek='ab3924',panel='952d20',gold='ffc039',dais='d54829',canvas='fff3cd',
                  strake='c67d42',wale='312723',rail='ce3724',screen='ebc490',rib='df843d')
    path = OUT/'funeiri.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.71,-1],[0,10,13],113,None),
             ('interior',[.5,.76,-1],[-12,3,2],35,(2,-9)),
             ('section',[0,0,-1],[0,18,0],72,(2,0)),
             ('joinery',[.61,.6,-1],[12,1.78,0],2.95,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].max(1)<0)&(tri[:,:,0].min(1)>-20)&(tri[:,:,2].max(1)<=26.01)
        if i==3:
            keep = (x>0)&(abs(z)<.3)&np.isin(roles,['dog','saddle','fence','pad'])
            tri[roles=='pad',:,1] += .58
            tri[roles=='saddle',:,1] += .29
            dogs = roles=='dog'
            tri[dogs,:,0] += np.sign(x[dogs,None]-12)*.27
            fence = roles=='fence'
            tri[fence,:,2] += np.sign(z[fence,None])*.39
            return keep
        return np.ones(len(tri),bool)
    compare('funeiri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
