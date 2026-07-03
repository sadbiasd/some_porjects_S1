# -*- coding：utf-8 -*-
# import sys
# print(sys.version)
# if sys.version_info < (3, 10):
#     # 为旧版本Python提供TypeAlias支持
#     from typing_extensions import TypeAlias
#     import typing
#     typing.TypeAlias = TypeAlias
# else:
#     from typing import TypeAlias
import xarray as xr
import numpy as np
import pandas as pd
import rioxarray
import matplotlib
matplotlib.use('TKAgg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cf
import geopandas as gpd
from shapely import Point
from xeofs.single import EOF, EOFRotator
from eofs.standard import Eof

def create_mask(shp_,ds):
    boundary_ = shp_.geometry.unary_union
    bounds_ = shp_.geometry.iloc[0]
    mask_np = np.zeros((len(ds.lat), len(ds.lon)), dtype=bool)
    for i, lat_i in enumerate(ds.lat):
        for j, lon_j in enumerate(ds.lon):
            pi_ = Point(lon_j, lat_i)
            mask_np[i, j] = boundary_.contains(pi_)
    return mask_np

def clip_nc(ds, shp):
    ds1 = ds.rio.write_crs('EPSG:4326')
    shp.crs = 'EPSG:4326'
    clip_ds = ds1.rio.clip(shp.geometry.values, shp.crs, drop=True)
    return clip_ds

def north_test(eof_,):
    # north_test
    original_eigenvalues = eof_.explained_variance().values
    n_samples = eof_.scores().sizes['time']
    erros_ = original_eigenvalues * np.sqrt(2 / n_samples)
    sig_mode = []
    for i in range(len(original_eigenvalues) - 1):
        if original_eigenvalues[i] - erros_[i] > original_eigenvalues[i + 1] + erros_[i + 1]:
            sig_mode.append(i)
        else:
            continue
    return sig_mode

def analyze_regional_loading(spatial_pattern_, mask_, F=0):
    #region_ = np.where(mask_, spatial_pattern_, np.nan)
    if F == 0:
        region_ = spatial_pattern_.where(mask_)
    else:
        region_ = spatial_pattern_

    stats = {}
    if region_.count() == 0:  #"""计算载荷一致性指数"""
        stats['coheren_index'] = 0
    else:
        positive_ = (region_>0).sum() / region_.count()
        negtive_ = (region_<0).sum() / region_.count()
        stats['coheren_index'] = max(positive_, negtive_)

    if region_.count() == 0:
        stats['signal_strength'] = 0
    else:
        stats['signal_strength'] = np.abs(region_).mean() / region_.std() if region_.std() > 0 else 0
    return stats

def reof_regionanalys(reof_, mask_):#对于REOF进行空间载荷分析选取模态
    all_reof_ = reof_.components()
    region_loading_ = []
    for mi in range(1, all_reof_.sizes['mode']+1):
        spatial_pattern_ = all_reof_.sel(mode=mi)
        region_loadingi = analyze_regional_loading(spatial_pattern_, mask_, F=1)
        region_loading_.append({'mode':mi, 'ex_var':reof_.explained_variance_ratio().sel(mode=mi).values,
                                'signal_strength':region_loadingi['signal_strength'], 'coheren_index':region_loadingi['coheren_index']})
    region_loading_.sort(key=lambda x: x['signal_strength'], reverse=True)
    return region_loading_

ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')#r'D:\FD\data_\1979_per_alltime.nc'
shp_ = gpd.read_file(r'D:\FD\data_\Ytz_upper\Export_Output.shp')
shp1_ = gpd.read_file(r'D:\FD\data_\Ytz_upper\mideast.shp')
mask_np = create_mask(shp_, ds)
mask_np1 = create_mask(shp1_, ds)

ds1 = clip_nc(ds, shp_)
ds_assin = ds1['sm'].assign_coords(time=np.arange(3285))

eof_ = EOF(n_modes=10, standardize=True, use_coslat=True)
eof_.fit(ds_assin, dim ='time')
reof_ = EOFRotator(n_modes=10,power=1)
reof_.fit(eof_)


print(reof_.explained_variance_ratio())
print(reof_.components())
print(reof_.scores())


sig_mode = north_test(eof_)
region_loading = reof_regionanalys(reof_, mask_np)
#print(sig_mode)
print(region_loading)


for mi in range(1,11):
    spatial_pattern_ = reof_.components().sel(mode=mi)
    #spatial_mask = np.where(mask_np1, spatial_pattern_, np.nan)
    shp1_path = r'D:\FD\data_\Ytz_upper\Ytz_up.shp'
    shp2_path = r'D:\FD\data_\China_shp\province_shp\province.shp'
    shp_file1 = r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
    ytz_shp, pro_shp, city_shp = gpd.read_file(shp1_path), gpd.read_file(shp2_path), gpd.read_file(shp_file1)
    lon, lat, ms = ds1['lon'].values, ds1['lat'].values, ds1['sm'].values
    # n = np.zeros((len(ds.lon), len(ds.lat)))
    n1_, n1_trend, n1_pvalue = np.zeros((len(ds.lon), len(ds.lat), 45)), np.zeros((len(ds.lon), len(ds.lat))), np.zeros((len(ds.lon), len(ds.lat)))
    lon_mesh, lat_mesh = np.meshgrid(lon, lat)

    figi, axi = plt.subplots(1, 1, figsize=(8, 6), subplot_kw={'projection': ccrs.PlateCarree()})
    axi.set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())
    axi.set_xticks(np.arange(90, 115, 5))
    axi.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontsize=10)
    axi.set_yticks(np.arange(25, 39, 5))
    axi.set_yticklabels(['25°N', '30°N', '35°N'], fontsize=10)

    cmp = plt.cm.coolwarm
    cmp.set_bad('white', alpha=0)

    normi = matplotlib.colors.Normalize(vmin=np.nanmin(spatial_pattern_), vmax=np.nanmax(spatial_pattern_))
    # aci = axi.contourf(lon_mesh,lat_mesh,val_grid,levels=np.arange(0,41,5),norm=normi,cmap='Spectral',transform=ccrs.PlateCarree())#
    aci = axi.pcolormesh(lon_mesh, lat_mesh, spatial_pattern_, norm=normi, cmap=cmp, transform=ccrs.PlateCarree())
    shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    axi.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(pro_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    axi.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    axi.add_feature(shp3_feature)
    cbi = figi.add_axes((0.15, 0.05, 0.7, 0.02))
    plt.colorbar(aci, cax=cbi, orientation='horizontal', extend='neither', pad=0.02, fraction=0.03, aspect=20)
    # plt.savefig(os.path.join(dir1,'%s_1.png'%(str(ti))))
    plt.show()