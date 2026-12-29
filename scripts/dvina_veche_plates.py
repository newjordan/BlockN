"""python -m scripts.dvina_veche_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dvina_veche import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='be763c',cedar='a05a32',tail='fcb735',socket='b44927',ice='b6d2de',
                  jade='118b80',sea='196366',gold='ffc447',red='b33321',snow='fbf6dc',
                  pearl='d5dcdf',aspen='adbcc6',blue='899bab',table='df9944',dais='c85423')
    name = 'dvina_veche'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.48,1],[0,15,0],81,None),
             ('interior',[.34,.85,-1],[0,3,0],29,(2,4)),
             ('section',[0,0,-1],[0,22,0],50,(2,0)),
             ('joinery',[.6,1,1],[5,6.3,12],3.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='socket'] += [.48,.35,-.48]
            return np.isin(r,['tail','socket'])
        if i==1:
            return (abs(x)<13)&(abs(z)<13)&(tri[:,:,1].max(1)<=9.5)&(r!='ice')
        if i==2:
            return (abs(x)<14)&(abs(z)<14)&(r!='ice')
        return r!='ice'
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
