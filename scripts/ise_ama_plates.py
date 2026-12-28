"""python -m scripts.ise_ama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ise_ama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='287488',pearl='fff8ec',gold='ffba34',kawara='234655',
                  hashira='ce3c24',rail='ef4d22',pale='cc3524',drum='d87635',
                  feather='ffbd1c',arbor='359083',cord='fff1bb',reed='ffcc68',rim='dd5224',
                  reel='af4124',weight='445362',king='c73924',ridge='ffb749')
    path = OUT/'ise_ama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.21,.92,1],[0,8,0],108,None),
             ('interior',[.55,.37,1],[0,8,39],17,None),
             ('section',[1,0,0],[0,10,32],31,None),
             ('joinery',[1,.57,.55],[.9,10.6,40],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<6.1)&(z>27)&(y<14)&~np.isin(roles,["sea","sill"])&~((x>4)&(roles!='board'))
        if i==2:
            return (x<.001)&(x>-7.1)&(z>12)
        if i==3:
            keep = (z>38)&np.isin(roles,['drum','arbor','feather'])
            v = tri[keep]-[0,10,40]
            c,s = np.cos(1.25),np.sin(1.25)
            tri[keep] = v@np.array([[1,0,0],[0,c,-s],[0,s,c]])+[0,10,40]
            tri[keep&(roles=='drum'),:,0] -= 1.5
            tri[keep&(roles=='arbor'),:,0] += 2.25
            tri[keep&(roles=='feather')] += [2.25,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('ise_ama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
