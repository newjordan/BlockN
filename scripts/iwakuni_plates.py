"""python -m scripts.iwakuni_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iwakuni import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(bank='87817b',landing='d79f62',floor='eeb676',panel='b76537',slat='eda856',counter='ffc349',hashira='b53f26',hook='e59d5b', heel='b46639', corbel='904123', cheek='374451', strap='374451',
                  bronze='467672', table='afac9f', foot='918c80', deck='edbc82',
                  transom='d48542', runner='fbc479', rail='c37a42', shoe='df984e')
    path = OUT/'iwakuni.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[2,.43,-1],[0,9,0],153,None),
             ('interior',[-1,.45,-.46],[103,6,0],36,(0,100)),
             ('section',[0,0,-1],[0,0,0],42,(2,0)),
             ('joinery',[.35,.55,-1],[-3.75,3.1,-2],2.1,None)]

    def filters(i):
        if i==3:
            x,y,z = tri.mean(1).T
            bands = np.isin(roles,['cheek','strap']) & (abs(x+3.75)<.1)
            stock = np.isin(roles,['heel','hook']) & (np.abs(tri[:,:,0]+3.75).min(1)<6)
            # Select by whole triangles in the lowest course using the arch datum.
            grid = np.arange(-18,19,1.5)
            depth = (tri[:,:,1]-np.interp(tri[:,:,0],grid,4.6*np.maximum(0,1-(grid/16.5)**2))).mean(1)
            keep = (z<-1.6) & (bands | (stock & (depth< -1.28)))
            tri[roles=='hook'] += [.13,.35,0]
            tri[bands,:,0] += .72
            return keep
        return np.ones(len(tri),bool)
    compare('iwakuni',tri,rgb,views,filters)


if __name__=='__main__':
    main()
