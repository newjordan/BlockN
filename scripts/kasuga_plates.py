"""python -m scripts.kasuga_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kasuga
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(path='d1bc98',pine='245549',needle='367462',hashira='cf3822',panel='b62116',
                  bark='593931',cypress='764336',ridge='342a28',billet='dd9e56',gold='ffca4c',
                  hook='467873',patina='36877b',crown='cb9633',lock='f7ac38',light='ffdf85',
                  bronze='473c2a',lintel='d3482b',chigi='d15c29',plate='ba3021',nuki='dc4726')
    path = OUT/'kasuga.glb'
    if '--reload' not in sys.argv:
        export(path,kasuga.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.52,-1],[0,6,6],126,None),
             ('interior',[-1,.34,-.55],[40,2,2],11,(0,38.7)),
             ('section',[-1,0,0],[-8.5,8,0],32,(0,-8.57)),
             ('joinery',[.55,.28,1],[-10,2.64,-39.04],2.1,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,1].max(1)<3.61) & (tri[:,:,0].mean(1)>36) & (tri[:,:,0].mean(1)<44)
        if i==2:
            return tri[:,:,0].mean(1)<0
        if i==3:
            x,y,z = tri.mean(1).T
            keep = (abs(x+10)<.5) & (abs(z+39.04)<.6) & (y>1.8) & np.isin(roles,['hook','lock','crown','patina','light','bronze','gold'])
            keep |= (abs(x+10)<.5) & (abs(z+40)<2) & (roles=='nuki')
            tri[roles=='hook',:,1] += .24
            tri[roles=='lock',:,2] += .42
            return keep
        return np.ones(len(tri),bool)
    compare('kasuga',tri,rgb,views,filters)


if __name__=='__main__':
    main()
