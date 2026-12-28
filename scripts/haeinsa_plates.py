"""python -m scripts.haeinsa_plates"""
import numpy as np
from core.architecture.haeinsa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(court='bfae91',column='a84023',gable='f4deb4',lattice='733421',
                  tie='16776a',rafter='428578',tablet='563529',index='b67138',
                  shelf='e59f59',standard='b65630',kusabi='2acbb2',strut='b43323')
    path = OUT/'haeinsa.glb'
    export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.69,-1],[0,3,0],89,None),
             ('interior',[.54,.28,-1],[6,2.3,15],10,(2,12)),
             ('section',[-1,0,0],[6,4,13],16,(0,6)),
             ('joinery',[.76,.56,-1],[7.2,1.75,15.25],1.36,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>12)&(y<5.4)
        if i==2:
            return (z>4)&((tri[:,:,0].min(1)<10.25)|np.isin(roles,["purlin","ishi","ridge"]))
        if i==3:
            keep = (abs(z-15.25)<.6)&(x<7.5)&(x>4.5)&np.isin(roles,['standard','shelf','kusabi'])
            tri[keep&(roles=='kusabi'),:,1] += .31
            tri[keep&(roles=='standard'),:,2] += .19
            return keep
        return np.ones(len(tri),bool)
    compare('haeinsa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
