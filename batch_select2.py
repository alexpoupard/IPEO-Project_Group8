"""Geographic sampling for SeasFire. No modifications to model inputs."""
from pathlib import Path
import numpy as np
import pandas as pd

CONTINENTS = ("Africa","North America","South America","Europe","Asia","Oceania")
REGIONS = CONTINENTS + ("Antarctica",)
CODES = {name:i+1 for i,name in enumerate(REGIONS)}

def load_geography(path, continent_column="CONTINENT", country_column="ADMIN"):
    """Load the provided countries.geojson in geographic longitude/latitude.
    Only Shapely >= 2 is needed, no GeoPandas dependency.
    """
    import json
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from shapely import make_valid
    geo = json.loads(Path(path).read_text())
    if geo.get("type") != "FeatureCollection":
        raise ValueError("Expected GeoJSON FeatureCollection.")
    groups={name:[] for name in (*REGIONS,"Canada")}
    for feature in geo["features"]:
        props=feature["properties"]
        if continent_column not in props:
            raise ValueError(f"Missing {continent_column}; available: {list(props)}")
        name=str(props[continent_column]).strip().title()
        geom=make_valid(shape(feature["geometry"]))
        if name in REGIONS:
            groups[name].append(geom)
        if str(props.get(country_column,"")).strip().casefold()=="canada":
            groups["Canada"].append(geom)
    polygons={name:unary_union(geoms) for name,geoms in groups.items() if geoms}
    if not set(CONTINENTS).issubset(polygons):
        raise ValueError("GeoJSON is missing one or more of the six inhabited continents.")
    return polygons


def build_geography(dataset, polygons):
    """Return ID-aligned per-pixel region codes, Canada mask and patch metadata.
    Uses raw (not normalised) latitude and longitude channels 12,13.
    Patch class = continent with most geographically mapped valid pixels.
    Africa exclusion uses any valid pixel in Africa, not just majority.
    Cache repeated coordinate tiles, which recur over time.
    """
    try:
        from shapely import intersects_xy as covers_xy  # includes the boundary (2.1+)
    except ImportError:
        from shapely import contains_xy as covers_xy  # 2.0; excludes exact boundary points
    from tqdm.auto import tqdm
    cache={}; codes=[]; canada=[]; rows=[]
    for i,rel in enumerate(tqdm(dataset.data,desc="Mapping geography")):
        raw=np.load(Path(dataset.folder)/rel,mmap_mode="r")
        lat=np.asarray(raw[12]); lon=np.asarray(raw[13])
        if np.nanmax(np.abs(lat))>90.01 or np.nanmax(np.abs(lon))>360.01:
            raise ValueError("Coordinates outside degree range; verify channel order.")
        lon=(lon+180)%360-180
        target=np.load(Path(dataset.folder)/rel.replace("_inputs","_targets"))
        key=(lat.tobytes(),lon.tobytes())
        if key not in cache:
            region=np.zeros(lat.shape,np.uint8)
            for name,code in CODES.items():
                if name in polygons:
                    hit=covers_xy(polygons[name],lon,lat)
                    region[(region==0)&hit]=code
            ca=covers_xy(polygons["Canada"],lon,lat) if "Canada" in polygons else np.zeros(lat.shape,bool)
            cache[key]=(region,ca)
        region,ca=cache[key]
        valid=target!=-1
        counts=np.bincount(region[valid].ravel(),minlength=len(CODES)+1)
        known=counts[1:]
        group=REGIONS[int(np.argmax(known))] if known.sum() else "Unknown"
        rows.append({"index":i,"path":rel,"continent":group,"has_africa":bool(counts[CODES["Africa"]]),
                     "valid_pixels":int(valid.sum()),"mapped_pixels":int(known.sum())})
        codes.append(region); canada.append(ca)
    return np.stack(codes),np.stack(canada),pd.DataFrame(rows)


def pixel_masks(codes, canada=None):
    out={name:codes==code for name,code in CODES.items()}
    if canada is not None: out["Canada"]=canada
    return out


def make_train_loader(dataset, metadata, strategy, batch_size=32, seed=323444, num_workers=0):
    """Five strategies, fixed per-step batch size; use same num_iters in train().
    Balanced and NA x3 sample WITH replacement; ratios hold in expectation.
    Unknown/Antarctica excluded from weighted strategies, retained in controls
    unless overlap with Africa in no_africa.
    """
    import torch
    from torch.utils.data import DataLoader,Subset,WeightedRandomSampler
    if list(metadata["path"]) != list(dataset.data):
        raise ValueError("Metadata is not aligned with dataset.data.")
    rng=np.random.default_rng(seed)
    generator=torch.Generator().manual_seed(seed)
    n=len(dataset); all_idx=np.arange(n)
    keep=all_idx[~metadata["has_africa"].to_numpy(dtype=bool)]
    kwargs=dict(batch_size=batch_size,num_workers=num_workers,generator=generator,drop_last=True)
    if strategy=="all":
        indices=all_idx
    elif strategy=="no_africa":
        indices=keep
    elif strategy=="random_remove":
        indices=rng.choice(all_idx,size=len(keep),replace=False)
    elif strategy in ("balanced","na_x3"):
        groups=metadata["continent"].to_numpy()
        counts=pd.Series(groups).value_counts()
        active=[c for c in CONTINENTS if counts.get(c,0)>0]
        if set(active)!=set(CONTINENTS):
            raise ValueError(f"Cannot balance all six continents; available: {active}")
        ratio={c:(3 if strategy=="na_x3" and c=="North America" else 1) for c in active}
        weights=np.array([ratio[g]/counts[g] if g in ratio else 0 for g in groups])
        sampler=WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),
                                      num_samples=max(n,batch_size),replacement=True,generator=generator)
        audit=pd.DataFrame({"continent":active,"unique_patches":[int(counts[c]) for c in active],
                            "expected_share":[ratio[c]/sum(ratio.values()) for c in active]})
        return DataLoader(dataset,sampler=sampler,**kwargs),audit
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    if len(indices)<batch_size:
        raise ValueError("Too few patches for a full batch.")
    audit=metadata.iloc[indices].continent.value_counts().rename("unique_patches").to_frame()
    audit["expected_share"]=audit.unique_patches/audit.unique_patches.sum()
    return DataLoader(Subset(dataset,indices.tolist()),shuffle=True,**kwargs),audit.reset_index().rename(columns={"index":"continent"})
