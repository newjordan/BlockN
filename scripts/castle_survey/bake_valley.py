"""Bake downsampled BVV DGM5 + DOP20 for the actual Schwangau valley (CC BY 4.0).
One bounded public WMS request per square, short immutable cache, four workers.
Baked map extent in metres: EPSG:25832 [627000,5266000] – [637000,5278000].
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,io,urllib.request,urllib.parse,zipfile,time
import numpy as np
from PIL import Image

BOUNDS=(627000,5266000,637000,5278000)

def fetch(url,path):
    if path.exists():return path.read_bytes()
    for i in range(3):
        try:
            with urllib.request.urlopen(url,timeout=45) as f:d=f.read()
            path.write_bytes(d);return d
        except OSError:
            if i==2:raise
            time.sleep(i+1)

def main(cache,out):
    x0,y0,x1,y1=BOUNDS;cache.mkdir(exist_ok=True,parents=True);out.mkdir(exist_ok=True,parents=True)
    g=np.full(((y1-y0)//25,(x1-x0)//25),np.nan,'f4');pic=Image.new('RGB',((x1-x0)//4,(y1-y0)//4));
    def height(tile):
        x,y=tile;name=f'{x}_{y}.zip'
        try:raw=fetch('https://download1.bayernwolke.de/a/dgm/dgm5xyz/'+name,cache/name)
        except urllib.error.HTTPError as exc:
            if exc.code==404:return x,y,np.full((40,40),np.nan)
            raise
        with zipfile.ZipFile(io.BytesIO(raw)) as z:pts=np.loadtxt(io.BytesIO(z.read(z.namelist()[0])))
        # Cell centres, row zero at north; retain the mean of each 5x5 cell group.
        gx=((pts[:,0]-x*1000)//5).astype(int);gy=((pts[:,1]-y*1000)//5).astype(int);arr=np.full((200,200),np.nan);arr[gy,gx]=pts[:,2];arr=np.nanmean(arr.reshape(40,5,40,5),axis=(1,3));return x,y,arr
    with ThreadPoolExecutor(4) as pool:
        for x,y,arr in pool.map(height,[(x,y) for y in range(y0//1000,y1//1000) for x in range(x0//1000,x1//1000)]):
            a,b=(x*1000-x0)//25,(y*1000-y0)//25;g[b:b+40,a:a+40]=arr
    assert np.isfinite(g).mean()>.90
    if not np.isfinite(g).all():
        from scipy.ndimage import distance_transform_edt
        idx=distance_transform_edt(~np.isfinite(g),return_distances=False,return_indices=True);g=g[tuple(idx)]
    np.savez_compressed(out/'schwangau-valley.npz',elevation=g,bounds=BOUNDS)
    def color(tile):
        x,y=tile;size=2000;params=dict(SERVICE='WMS',VERSION='1.1.1',REQUEST='GetMap',LAYERS='by_dop20c',STYLES='',SRS='EPSG:25832',BBOX=f'{x},{y},{x+size},{y+size}',WIDTH=500,HEIGHT=500,FORMAT='image/jpeg')
        raw=fetch('https://geoservices.bayern.de/od/wms/dop/v1/dop20?'+urllib.parse.urlencode(params),cache/f'dop-{x}-{y}.jpg');return x,y,Image.open(io.BytesIO(raw)).convert('RGB')
    with ThreadPoolExecutor(4) as pool:
        for x,y,im in pool.map(color,[(x,y) for x in range(x0,x1,2000) for y in range(y0,y1,2000)]):pic.paste(im,((x-x0)//4,(y1-y-2000)//4))
    pic.save(out/'schwangau-valley.jpg',quality=90,subsampling=0);print(g.shape,pic.size)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('out',type=Path);args=p.parse_args();main(args.cache,args.out)
