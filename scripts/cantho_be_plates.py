"""python -m scripts.cantho_be_plates [--reload]"""
import sys
import numpy as np
from core.architecture.cantho_be import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(floor='b64b22',mangrove='e19741',peg='fff2a6',river='417779',lacquer='db3420',
                  leaf='d89546',palm='a45220',straw='ffdd89',rust='8c311e',collar='efae58',
                  arch='9e3d19',lime='98ca3a',mango='ffb414',dragon='e62754',tray='743719')
    name = 'cantho_be'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.62,.58],[0,7,0],128,None),
             ('interior',[1,.45,.6],[0,5,0],27,None),
             ('section',[-1,0,0],[0,10,0],72,(0,0)),
             ('joinery',[1,.54,.77],[0,.45,2.74],2.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = np.isin(r,['floor','mangrove','peg'])&(abs(x)<.4)&(z>-2.5)
            tri[keep&(r=='peg'),:,0] += .57
            return keep
        if i==1:
            return (r=="river") | ((z<7)&(x<10)&(z> -10)&((y<8.2) | (z< -5)))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
