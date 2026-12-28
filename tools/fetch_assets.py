"""Downloads CC0 assets from Poly Haven (https://polyhaven.com/license) into ./ph, checking the published MD5."""
import json, os, sys, hashlib, subprocess, concurrent.futures as cf
UA="streetloom-dev"
MODELS={"modular_urban_apartments_facade":"2k","modular_factory_facade":"2k","modular_fire_escape":"1k","street_lamp_01":"1k","street_lamp_02":"1k","fire_hydrant":"1k","covered_car":"2k","jacaranda_tree":"2k","tree_small_02":"1k","metal_trash_can":"1k","utility_box_01":"1k","utility_box_02":"1k","modular_street_seating":"1k","concrete_road_barrier":"1k","exterior_aircon_unit":"1k","trashbag":"1k","water_manhole_cover":"1k","shrub_03":"1k","rollershutter_door":"1k","old_tyre":"1k","cardboard_box_01":"1k"}
TEX={"asphalt_02":"2k","clean_asphalt":"2k","concrete_pavement":"2k","pavement_03":"2k","brick_wall_006":"2k","red_brick":"2k","brown_brick_02":"2k","grey_plaster_02":"2k","concrete_tile_facade":"2k","bitumen":"1k","leafy_grass":"1k","concrete_wall_008":"2k"}
def get(u): return json.loads(subprocess.run(["curl","-sf","-A",UA,u],capture_output=True,check=True).stdout)
def dl(job):
    url,path,md5=job
    if not(os.path.exists(path) and hashlib.md5(open(path,'rb').read()).hexdigest()==md5):
        os.makedirs(os.path.dirname(path),exist_ok=True)
        subprocess.run(["curl","-sfL","--retry","3","-A",UA,"-o",path,url],check=True)
        assert hashlib.md5(open(path,'rb').read()).hexdigest()==md5,(path,"md5")
    return os.path.getsize(path)
jobs=[]
for k,r in MODELS.items():
    try: f=get(f"https://api.polyhaven.com/files/{k}")
    except Exception as e: print("skip",k,e); continue
    g=f["gltf"][r]["gltf"]; d=f"ph/models/{k}"
    jobs.append((g["url"],f"{d}/{k}.gltf",g["md5"]))
    for p,i in g["include"].items(): jobs.append((i["url"],os.path.join(d,os.path.normpath("/"+p)[1:]),i["md5"]))
for k,r in TEX.items():
    try: f=get(f"https://api.polyhaven.com/files/{k}")
    except Exception as e: print("skip",k,e); continue
    for m in ("Diffuse","nor_gl","arm"):
        if m in f: i=f[m][r]["jpg"]; jobs.append((i["url"],f"ph/textures/{k}/{m}.jpg",i["md5"]))
        else: print("no",m,"in",k,list(f)[:12])
base="https://dl.polyhaven.org/file/ph-assets/"
jobs.append((base+"HDRIs/hdr/2k/kloofendal_48d_partly_cloudy_puresky_2k.hdr","ph/sky.hdr","2eba3a4d7eeb23cbfbeca364c97e7980"))
jobs.append((base+"Models/png/2k/jacaranda_tree/jacaranda_tree_leaves_alpha_2k.png","ph/leaves_alpha.png","9f8afd60299fd936ef95a4c3235102cf"))
with cf.ThreadPoolExecutor(6) as ex: s=list(ex.map(dl,jobs))
print(len(s),"files",sum(s)/1e6,"MB")
