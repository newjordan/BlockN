"""python -m scripts.himuro_plates [--reload]"""
import sys
import numpy as np
from core.architecture import himuro
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pillar='b9341a',vent='ce6532',ridge='dca63c',ice='9bedff',lining='e7bd87',
                  rib='a34419',key='ffdc10',hub='cc5521',cog='ffae42',dog='ffe1a1',
                  shaft='824022',rack='ac2816',leaf='dc9245',guide='ae341c',bearing='559285')
    path = OUT/'himuro.glb'
    if '--reload' not in sys.argv:
        export(path,himuro.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.32,-1],[0,17,0],104,None),
             ('interior',[.65,.62,-1],[11,6,0],40,None),
             ('section',[0,.04,-1],[0,20,0],83,None),
             ('joinery',[1,.55,-.66],[12,7,-21.2],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        # Use member centres for box stock so cuts never leave loose triangles.
        boxes = np.isin(roles,['lining','rib','ice','dog','rack','pillar','nuki','tie','vent','ishi'])
        for coord in (x,y,z):
            coord[boxes] = coord[boxes].reshape(-1,12).mean(1).repeat(12)
        if i==1:
            return (y<15)&(z>-9.5)&(x<23)&((z>3)|~np.isin(roles,['lining','rib'])|(x<8))
        if i==2:
            return ((z>=-.3)&(z<=5)) | ((z>0)&np.isin(roles,['nuki','pillar','ishi']))
        if i==3:
            keep = (x>0)&((abs(y-7)<1.8)|(roles=="rack"))&np.isin(roles,['hub','key','cog','dog','rack','shaft','stop'])
            tri[roles=='key',:,2] -= 1.1
            tri[np.isin(roles,['shaft','stop']),:,0] += .84
            return keep
        return np.ones(len(tri),bool)
    compare('himuro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
