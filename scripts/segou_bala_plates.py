"""python -m scripts.segou_bala_plates [--reload]"""
import sys
import numpy as np
from core.architecture.segou_bala import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='dbad78',river='398c95',ink='291d32',rust='b3391e',chalk='fff2c8',
                  fork='913c22',rail='ce7934',drift='ffcd43',cord='fff2cc',gold='ffca27',
                  gourd='ffc02e',ochre='ed7316',straw='f0b45c',seat='85341d',key='492125')
    name = 'segou_bala'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.23,.86,-1],[0,11,14],102,None),
             ('interior',[.48,.24,-1],[0,6,37],11,(2,34)),
             ('section',[-1,0,0],[0,19,26],46,(0,-.1)),
             ('joinery',[.78,.52,-1],[4.48,3.53,35],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<6)&(z>34)&(z<36)&(y<4)&np.isin(r,['fork','rail','drift'])
            tri[keep&(r=='drift'),:,2] -= 1.08
            tri[keep&(r=='rail'),:,1] += .92
            return keep
        if i==2:
            return (abs(x)<5.5)&(z>0)
        if i==1:
            return (abs(x)<6)&(z>33)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
