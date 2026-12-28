"""python -m scripts.ayutthaya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ayutthaya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='266981',gold='ffc047',flame='ff9527',lacquer='9f241e',jade='09877b',
                  tile='dc4424',ridge='f6b63e',vermilion='ca301a',lug='af5121',sweep='f9b248',
                  blade='be3420',pin='177684',button='154553',beam='ba7741',rib='efac64')
    path = OUT/'ayutthaya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,1,1],[0,4,0],113,None),
             ('interior',[.46,.51,1],[9,3,0],18,None),
             ('section',[1,0,0],[9,10,0],25,None),
             ('joinery',[1,.68,.34],[17,2,3],2.4,None)]
    x,y,z = tri.mean(1).T
    local = (abs(x-9)<7.1)&(abs(z)<5)&(r!='water')
    def filters(i):
        if i==1:
            return local&(y<5.8)&((z<0)|(y<1.3)|(r=="tie"))&~np.isin(r,["rafter","jade","tile","flame","mast"])&~((r=="gold")&((abs(z)>3.2)|((abs(x-9)>5.3)&(y>4))))
        if i==2:
            return local&(x<9.11)
        if i==3:
            keep = (abs(x-17)<.5)&(z>1)&(z<7)&np.isin(r,['lug','sweep','pin','button'])
            tri[keep&(r=='lug'),:,0] += .36*np.sign(x[keep&(r=='lug'),None]-17)
            tri[keep&np.isin(r,['pin','button'])] += [.92,.47,0]
            return keep
        return np.ones(len(tri),bool)
    compare('ayutthaya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
