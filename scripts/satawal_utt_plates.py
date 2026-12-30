"""python -m scripts.satawal_utt_plates [--reload]"""
import sys
import numpy as np
from core.architecture.satawal_utt import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tie='bf5931',trunk='885124',sennit='ffd444',straw='bc853d',leaf='c88e4e',palm='d09b58',
                  chalk='fffddd',ochre='db3821',breadfruit='834322',screen='542516',lagoon='238895',sand='e6cf95',
                  ridge='632b17',rafter='8a3816',batten='d49153',brace='a85c27',king='783717',plate='893a18')
    name = 'satawal_utt'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.42,.48,-1],[0,6,4],118,None),
             ('interior',[.14,.17,-1],[1,6,0],28,None),
             ('section',[0,0,-1],[0,8,0],28,None),
             ('joinery',[.48,.39,-1],[8,6,0],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='tie',:,1] += .72
            for k in (-1,1):
                tri[(r=='sennit')&(z*k>0),:,2] += k*.86
            return (abs(z)<.5)&(x>5)&(x<10)&np.isin(r,['tie','trunk','sennit'])
        if i==2:
            return (abs(x)<13)&(abs(z)<2)
        if i==1:
            return (abs(x)<13)&(z> -9)&(z<14)&~np.isin(r,['straw','leaf','palm'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
