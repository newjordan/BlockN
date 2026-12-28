"""python -m scripts.adum_plates [--reload]"""
import sys
import numpy as np
from core.architecture.adum import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drum='b55029',finger='ffbe44',straw='ebad56',ochre='b74c19',
                  charcoal='392c33',lime='ffebc7',red='c84121',coal='31242e',
                  band='ffc34a',earth='b86943',post='61291b',seat='e89842',
                  crest='f9c53a',rafter='b6632e',purlin='f1ac58',dais='efbc71')
    path = OUT/'adum.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.73,-1],[0,7,0],103,None),
             ('interior',[.29,.61,-1],[0,2,1],24,(2,-4)),
             ('section',[0,0,-1],[0,13,0],31,(2,0)),
             ('joinery',[.44,.75,-1],[0,23.6,-2.45],5.7,None)]

    def filters(i):
        x,y,z = tri.reshape(-1,36,3).mean(1).repeat(12,axis=0).T
        center = (abs(x)<12)&(abs(z)<12)
        if i==1:
            return center&(y<6)&(z>-5)
        if i==2:
            return center&(abs(z)<3)
        if i==3:
            keep = center&(z<0)&(abs(x)<-.72*z)&np.isin(roles,['finger','drum'])
            moving = keep&(roles=='finger')
            tri[moving,:,2] -= 1.75
            tri[moving,:,1] += .4
            return keep
        return np.ones(len(tri),bool)
    compare('adum',tri,rgb,views,filters)


if __name__=='__main__':
    main()
