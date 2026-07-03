# -*- coding：utf-8 -*-
import os
import numpy as np
import pandas as pd
import xarray as xr
import metpy.calc as cal
import scipy.constants as cons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import cartopy.feature as cf
import cartopy.crs as cc
from matplotlib.patches import Rectangle
from metpy.calc import dewpoint_from_specific_humidity, parcel_profile, cape_cin, lifted_index
from metpy.units import units
from numba import jit
import geopandas as gpd
import calendar


#merge_data
# dir = '/data1/data/SURF_CLI_CHN_MUL_DAY_V3.0/datasets/Yunnan/pre'
# fl = os.listdir(dir)
# df1 = pd.DataFrame(index=pd.date_range(start='1960-01-01', end='2020-12-31', freq='D'))
# print(df1)
# for ind, fi in enumerate(fl):
#     da = pd.read_csv(os.path.join(dir,fi), header=None, names=['sta','lat','lon','altitude','yr','mn','day','pre1', 'pre2', 'pre3','1','2','3'])
#     da.loc[(da['pre3'] >=10000) & (da['pre3'] <= 99999), 'pre3'] = 0
#     da.loc[da['pre3'] == -999, 'pre3'] = 0
#     # for ind1, dai in da.iterrows():
#     #     datei = pd.to_datetime(dai['yr'], dai['mn'], dai['day'])
#     #     df1.at[datei,ind] = dai['pre3']
#     da['date'] = pd.to_datetime({'year':da['yr'], 'month':da['mn'], 'day':da['day']})#da['date'] = da.apply( lambda row: pd.to_datetime(f"{int(row['yr'])}-{int(row['mn'])}-{int(row['day'])}"), axis=1)
#     da_col = da.set_index('date')['pre3']
#     #print(np.unique(da['sta']))
#     df1[np.unique(da['sta'])[0]] = da_col.reindex(df1.index)
#     df1[np.unique(da['sta'])[0]] = df1[np.unique(da['sta'])[0]].fillna(0)

#df1.to_csv('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/yunnan_sta_pre.csv')

#recognize rainstorm
# df1 = pd.read_csv(r'D:\pythonProject5\pattent\yunnan_sta_pre.csv', index_col=0)
# # for i in range(1, 129):
# #     dfi = pd.DataFrame()
# #     for ind, ri in df1.iterrows():
# #         ri['rain_sta'] =
# df1['rainsta'] = (df1> 500).sum(axis=1)
# # result_df = pd.crosstab(index=df1.index, columns=df1.columns, values=df1['rainsta'], aggfunc='any', dropna=False).fillna(0).astpe(int)
# # result_df['rain_stanum'] = result_df.sum(axis=1)
# # print(result_df)
# for i in range(1,129):
#     dfi = df1[df1['rainsta']==i]
#     dfi.to_csv(r'D:\pythonProject5\pattent\%d.csv'%(i))
#calc K CAPE
def calc_k(tem, shum):
    t850, t500, t700 = (tem.sel(plev=85000).values - 273.15) * units('degC'), (tem.sel(plev=50000).values - 273.15) * units('degC'), (tem.sel(plev=70000).values - 273.15)  * units('degC')
    q850, q700 = shum.sel(plev=85000).values*1000, shum.sel(plev=70000).values*1000
    dewp850, dew700 = dewpoint_from_specific_humidity(850*units.hPa, q850*units('g/kg')), dewpoint_from_specific_humidity(700*units.hPa, q700*units('g/kg'))
    k_index = (t850 - t500) + dewp850 -(t700 - dew700)
    return k_index
def cal_CAPE(tem, shum, parcel_start=0):
    t, td = [], []
    for pi in tem.plev.values:
        ti, si = (tem.sel(plev=pi).values - 273.15) * units('degC'), (shum.sel(plev=pi).values*1000) * units('g/kg')
        dewi = dewpoint_from_specific_humidity((pi / 100) * units.hPa, si)
        t.append(ti.magnitude), td.append(dewi.magnitude)
    p = (tem.plev.values / 100) * units('hPa')
    parcel_ = parcel_profile(p, t[parcel_start]* units('degC'), td[parcel_start]* units('degC')).to('degC')
    #print(np.array(t).shape)#(p.shape, parcel_.shape,len(t * units('degC')), len(td * units('degC')))
    cape,_ = cape_cin(p, np.array(t).reshape(17,) * units('degC'), np.array(td).reshape(17,) * units('degC'), parcel_)
    #li = lifted_index(p, t, td)
    return cape.magnitude

# @jit(nopython=True)
# def dry_adiabat(T0, p0, p):
#     """干绝热温度变化 (Poisson方程)"""
#     Rd_cp = 0.2854  # Rd/Cp
#     return T0 * (p / p0)**Rd_cp
# def saturation_vapor_pressure(T):
#     """T in Kelvin, 返回水汽压 (Pa)"""
#     return 610.78 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
# def moist_adiabat(T, p, Lv=2.5e6, eps=0.622, Rd=287.04, Cp=1004):
#     """近似湿绝热递减率 (dT/dp)"""
#     es = saturation_vapor_pressure(T)
#     rs = eps * es / (p - es)  # 饱和混合比
#     dTdp = (Rd * T + Lv * rs) / (p * (Cp + Lv**2 * rs * eps / (Rd * T**2)))
#     return dTdp
# def calculate_lcl(T, Td, p):
#     """计算LCL气压 (hPa)"""
#     A = 1 / (Td + 273.15 - 56)
#     B = np.log(T / Td) / 800
#     return p * (Td / T)**(1 / (A - B))
# def calculate_cape_numba(p, T, Td):
#     """
#     用Numba加速的CAPE计算 (单位: hPa, K)
#     参数:
#         p: 气压 (hPa) [n_levels]
#         T: 温度 (K) [n_levels]
#         Td: 露点 (K) [n_levels]
#     返回:
#         CAPE (J/kg)
#     """
#     # 常量
#     g = 9.81  # 重力加速度 (m/s²)
#     Rd = 287.04  # 干空气气体常数 (J/kg/K)
#
#     n = len(p)
#     T_parcel = np.zeros(n)
#     buoyancy = np.zeros(n)
#
#     # 起始气块 (地面)
#     T_parcel[0] = T[0]
#     p0 = p[0]
#
#     # 计算LCL
#     p_lcl = calculate_lcl(T[0] - 273.15, Td[0] - 273.15, p0)  # 需转°C
#
#     # 干绝热上升 (地面到LCL)
#     for k in range(1, n):
#         if p[k] >= p_lcl:
#             T_parcel[k] = dry_adiabat(T_parcel[0], p0, p[k])
#         else:
#             break
#
#     # 湿绝热上升 (LCL到EL)
#     for k in range(k, n):
#         dp = p[k] - p[k - 1]
#         dTdp = moist_adiabat(T_parcel[k - 1], p[k - 1] * 100)  # hPa转Pa
#         T_parcel[k] = T_parcel[k - 1] + dTdp * dp
#
#     # 计算浮力 (Buoyancy = g * (T_parcel - T_env) / T_env)
#     for k in range(n):
#         buoyancy[k] = g * (T_parcel[k] - T[k]) / T[k]
#
#     # 积分正浮力区域 (CAPE)
#     cape = 0.0
#     for k in range(n - 1):
#         if buoyancy[k] > 0:
#             dz = -Rd * (T[k] + T[k + 1]) / (2 * g) * np.log(p[k + 1] / p[k])
#             cape += buoyancy[k] * dz
#
#     return cape

# def compute_cape(pressure, temperature, dewpoint):
#     """
#     简化版计算 CAPE，输入为多维数组，维度为 [level, ...]，例如 [level, lat, lon]。
#     参数:
#         pressure: 气压 [hPa]，从高到低排列（如 1000 -> 100 hPa）
#         temperature: 环境温度 [K]，shape 与 pressure 相同
#         dewpoint: 露点温度 [K]，shape 与 pressure 相同
#     返回:
#         CAPE 值，单位 J/kg，shape 为 [...], 即不包含 level 的维度
#     """
#
#     Rd = 287.05  # 干空气气体常数 J/(kg·K)
#     Cp = 1005.0  # 干空气定压比热容 J/(kg·K)
#     g = 9.80665  # 重力加速度 m/s²
#     epsilon = 0.622  # 水汽与干空气气体常数比
#
#     # 获取维度信息
#     p = np.asarray(pressure)
#     T = np.asarray(temperature)
#     Td = np.asarray(dewpoint)
#
#     # 确保 pressure 是从高到底（大到小）
#     if p[0] < p[-1]:
#         p = p[::-1]
#         T = T[::-1, ...]
#         Td = Td[::-1, ...]
#
#     # 计算饱和水汽压（Tetens公式），单位 hPa
#     es = 6.112 * np.exp(17.67 * (Td - 273.15) / (Td - 29.65))
#     # 计算实际混合比 w
#     w = epsilon * es / (p[:, None, None] - es)
#
#     # 计算抬升气团的温度（简化：干-湿绝热线拼接）
#     T_parcel = np.empty_like(T)
#     T_parcel[0, ...] = T[0, ...]  # 起始点为 T
#     for k in range(1, p.shape[0]):
#         dp = p[k-1] - p[k]
#         # 使用干绝热线公式近似 parcel 升温过程（简化处理）
#         T_parcel[k, ...] = T_parcel[k-1, ...] * (p[k] / p[k-1])**(Rd / Cp)
#
#     # 计算浮力项 (T_parcel - T_env)/T_env * g
#     delta_T = T_parcel - T
#     buoyancy = g * delta_T / T
#
#     # 层厚（按 lnP 近似积分）
#     ln_p = np.log(p)
#     dp_ln = np.diff(ln_p)
#     layer_thickness = Rd * T[1:, ...] / g * dp_ln[:, None, None]
#
#     # CAPE 积分（只取正浮力部分）
#     positive_buoyancy = np.maximum(buoyancy[1:, ...], 0.0)
#     cape = np.sum(positive_buoyancy * layer_thickness, axis=0)
#
#     return cape
# def compute_cape(pressure, temperature, specific_humidity):
#     """
#     简化版计算 CAPE，输入为多维数组，维度为 [level, ...]，例如 [level, lat, lon]。
#     参数:
#         pressure: 气压 [hPa]，从高到低排列（如 1000 -> 100 hPa）
#         temperature: 环境温度 [K]，shape 与 pressure 相同
#         specific_humidity: 比湿 [kg/kg]，shape 与 pressure 相同
#     返回:
#         CAPE 值，单位 J/kg，shape 为 [...], 即不包含 level 的维度
#     """
#
#     Rd = 287.05  # 干空气气体常数 J/(kg·K)
#     Cp = 1005.0  # 干空气定压比热容 J/(kg·K)
#     g = 9.80665  # 重力加速度 m/s²
#     epsilon = 0.622  # 水汽与干空气气体常数比
#
#     # 获取维度信息
#     p = np.asarray(pressure)
#     T = np.asarray(temperature)
#     q = np.asarray(specific_humidity)
#
#     # 确保 pressure 是从高到底（大到小）
#     if p[0] < p[-1]:
#         p = p[::-1]
#         T = T[::-1, ...]
#         q = q[::-1, ...]
#
#     # 计算水汽压 e [hPa]
#     e = (q * p[:, None, None]) / (epsilon + (1 - epsilon) * q)
#
#     # 根据水汽压反推露点温度 [K]
#     ln_ratio = np.log(e / 6.112)
#     Td = (243.5 * ln_ratio) / (17.67 - ln_ratio) + 273.15
#
#     # 计算饱和水汽压（Tetens公式），单位 hPa
#     es = 6.112 * np.exp(17.67 * (Td - 273.15) / (Td - 29.65))
#     # 计算实际混合比 w
#     w = epsilon * es / (p[:, None, None] - es)
#
#     # 计算抬升气团的温度（简化：干-湿绝热线拼接）
#     T_parcel = np.empty_like(T)
#     T_parcel[0, ...] = T[0, ...]  # 起始点为 T
#     for k in range(1, p.shape[0]):
#         dp = p[k-1] - p[k]
#         # 使用干绝热线公式近似 parcel 升温过程（简化处理）
#         T_parcel[k, ...] = T_parcel[k-1, ...] * (p[k] / p[k-1])**(Rd / Cp)
#
#     # 计算浮力项 (T_parcel - T_env)/T_env * g
#     delta_T = T_parcel - T
#     buoyancy = g * delta_T / T
#
#     # 层厚（按 lnP 近似积分）
#     ln_p = np.log(p)
#     dp_ln = np.diff(ln_p)
#     layer_thickness = Rd * T[1:, ...] / g * dp_ln[:, None, None]
#
#     # CAPE 积分（只取正浮力部分）
#     positive_buoyancy = np.maximum(buoyancy[1:, ...], 0.0)
#     cape = np.sum(positive_buoyancy * layer_thickness, axis=0)
#
#     return cape
def compute_cape_fixed(pressure, temperature, specific_humidity):
    """
    修正版 CAPE 计算，支持多维输入 [level, ...]
    返回 CAPE 形状为 [...]（去除 level 维度）
    """
    # 常数
    Rd = 287.05  # J/(kg·K)
    Cp = 1005.0  # J/(kg·K)
    g = 9.80665  # m/s²
    epsilon = 0.622
    Lv = 2.5e6   # 水汽潜热 J/kg

    # 确保气压从大到小
    p = np.asarray(pressure)
    T = np.asarray(temperature)
    q = np.asarray(specific_humidity)
    if p[0] < p[-1]:
        p = p[::-1]
        T = T[::-1, ...]
        q = q[::-1, ...]

    # 计算水汽压 (hPa)
    e = q * p[..., None, None] / (epsilon + (1 - epsilon) * q)

    # 计算露点温度 (K) - 修正公式
    a, b, c = 6.112, 17.62, 243.12
    Td = (c * np.log(e / b)) / (a - np.log(e / b)) + 273.15

    # 计算 LCL (抬升凝结高度)
    T_surface = T[0, ...]
    Td_surface = Td[0, ...]
    p_lcl = p[0] * (Td_surface / T_surface)**(1 / (0.2854 * (1 - 0.28 * q[0, ...])))

    # 初始化气块温度
    T_parcel = np.zeros_like(T)
    T_parcel[0, ...] = T_surface

    # 干绝热上升 (到 LCL)
    for k in range(1, len(p)):
        if (p[k] >= p_lcl).all():
            T_parcel[k, ...] = T_parcel[k-1, ...] * (p[k] / p[k-1])**(Rd / Cp)
        else:
            break

    # 湿绝热上升 (LCL 以上)
    for k in range(k, len(p)):
        rs = epsilon * e[k, ...] / (p[k] - e[k, ...])  # 饱和混合比
        T_m = g * (1 + Lv * rs / (Rd * T_parcel[k-1, ...])) / (Cp + Lv**2 * rs / (Rd * T_parcel[k-1, ...]**2))
        T_parcel[k, ...] = T_parcel[k-1, ...] - T_m * (p[k-1] - p[k]) * 100 / (g * 0.5)  # 近似Δz

    # 计算浮力和 CAPE
    buoyancy = g * (T_parcel - T) / T
    ln_p = np.log(p)
    layer_thickness = -(Rd * T[1:, ...] / g * np.diff(ln_p)[..., None, None])
    cape = np.sum(np.maximum(buoyancy[1:, ...], 0) * layer_thickness, axis=0)

    return cape

#categression rainstorm event
df1 = pd.read_csv(r'/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/5.csv', index_col=0)
u_dir, v_dir, shum_dir = '/data1/data/ERA5-daily/pressure_levels/uwnd/', '/data1/data/ERA5-daily/pressure_levels/vwnd/', '/data1/data/ERA5-daily/pressure_levels/shum/'
u_np, v_np, shum_np = np.zeros((41,41,len(df1.index))), np.zeros((41,41,len(df1.index))), np.zeros((41,41,len(df1.index)))
u_np1, v_np1,u_np2, v_np2,u_np3, v_np3,u_np4, v_np4 = np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index))),np.zeros((41,41,len(df1.index)))
feati = np.zeros((len(df1.index), 11))
yn_ = gpd.read_file('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/yn_Export_Output.shp')
for ind, di in enumerate(df1.index):
    datei = pd.to_datetime(di)
    yri, mni, dii = datei.year, datei.month, datei.day
    u_dir1, v_dir1, shum_dir1 = os.path.join(u_dir, str(yri)), os.path.join(v_dir, str(yri)), os.path.join(shum_dir, str(yri))
    u_ds, v_ds, q_ds = xr.open_dataset(os.path.join(u_dir1, 'era5.uwnd.%04d%02d%02d.nc'%(yri, mni, dii))), xr.open_dataset(os.path.join(v_dir1, 'era5.vwnd.%04d%02d%02d.nc'%(yri, mni, dii))), xr.open_dataset(os.path.join(shum_dir1, 'era5.shum.%04d%02d%02d.nc'%(yri, mni, dii)))
    u_da, v_da, q_da = u_ds['u'].sel(lon=slice(97,107),lat=slice(20,30)), v_ds['v'].sel(lon=slice(97,107),lat=slice(20,30)), q_ds['q'].sel(lon=slice(97,107),lat=slice(20,30))
    u_np[:,:,ind], v_np[:,:,ind] = u_da.sel(plev=92500).values, v_da.sel(plev=92500).values
    u_np1[:, :, ind], v_np1[:, :, ind] = u_da.sel(plev=85000).values, v_da.sel(plev=85000).values
    u_np2[:, :, ind], v_np2[:, :, ind] = u_da.sel(plev=70000).values, v_da.sel(plev=70000).values
    u_np3[:, :, ind], v_np3[:, :, ind] = u_da.sel(plev=50000).values, v_da.sel(plev=50000).values
    u_np4[:, :, ind], v_np4[:, :, ind] = u_da.sel(plev=20000).values, v_da.sel(plev=20000).values
    lon1, lat1 = np.meshgrid(q_da.lon, q_da.lat)
    dx, dy = cal.lat_lon_grid_deltas(lon1, lat1)
    div_q = np.zeros((q_da.plev.shape[0], 41,41))
    for ind2, pi in enumerate(q_da.plev.values):
        ui, vi, qi = u_da.sel(plev=pi).values, v_da.sel(plev=pi).values, q_da.sel(plev=pi).values
        qu, qv = ui * qi /(cons.g*10**(-2)), vi * qi /(cons.g*10**(-2))
        div_q[ind2,:,:] = cal.divergence(u=qu.reshape(41,41), v=qv.reshape(41,41), dx=dx, dy=dy)
    total_qi = np.trapezoid(div_q[::-1], q_da.plev.values[::-1]/100, axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
    shum_np[:,:,ind] = total_qi
feati[:,0], feati[:, 1], feati[:, 2], feati[:,3], feati[:, 4] = np.nanmean(u_np, axis=(0,1)), np.nanmean(u_np1, axis=(0,1)), np.nanmean(u_np2, axis=(0,1)), np.nanmean(u_np3, axis=(0,1)), np.nanmean(u_np4, axis=(0,1))
feati[:,5], feati[:, 6], feati[:, 7], feati[:,8], feati[:, 9] = np.nanmean(v_np, axis=(0,1)), np.nanmean(v_np1, axis=(0,1)), np.nanmean(v_np2, axis=(0,1)), np.nanmean(v_np3, axis=(0,1)), np.nanmean(v_np4, axis=(0,1))
feati[:, 10] = np.nanmean(shum_np, axis=(0,1))

scaler = StandardScaler()
fea_scaled = scaler.fit_transform(feati)
distortions, silhouette_scores = [],[]
#k_range = range(2,10)
for ki in range(2,21):
    kmeans = KMeans(n_clusters=ki, random_state=42)#init='k-means++'
    kmeans.fit(fea_scaled)
    distortions.append(kmeans.inertia_)
    # 计算轮廓系数（可选）
    if len(np.unique(kmeans.labels_)) > 1:  # 避免单一簇的情况
        silhouette_scores.append(silhouette_score(fea_scaled, kmeans.labels_))
    else:
        silhouette_scores.append(np.nan)
fig1,ax1 = plt.subplots(1,2,figsize=(8,6))
ax1[0].plot(np.arange(2,21), distortions, 'ro-')
ax1[1].plot(np.arange(2,21), silhouette_scores, 'bo-')
#fig1.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/1-1.jpg', dpi=300)
#plt.show()
#df2 = pd.DataFrame(feati)
kmeans2 = KMeans(n_clusters=3, random_state=42)#init='k-means++'
kmeans2.fit(fea_scaled)
df1['cluster'] = kmeans2.labels_
fig2, ax2 = plt.subplots(1,3, figsize=(10,4), subplot_kw={'projection': cc.PlateCarree()}, sharey=True)
fig3, ax3 = plt.subplots(1,3, figsize=(10,4), subplot_kw={'projection': cc.PlateCarree()}, sharey=True)
fig4, ax4 = plt.subplots(1,3, figsize=(10,4), subplot_kw={'projection': cc.PlateCarree()}, sharey=True)
#ax2[1,1].axis('off'), ax3[1,1].axis('off')
z_dir, t_dir = '/data1/data/ERA5-daily/pressure_levels/hgt/', '/data1/data/ERA5-daily/pressure_levels/temp/'
spec_ds1 = xr.open_dataset(r'/data1/data/ERA5-daily/pressure_levels/shum/2020/era5.shum.20200101.nc')
spec_ds = spec_ds1.sel(lon=slice(70, 130), lat=slice(0, 60))
spec_ds2 = spec_ds1.sel(lon=slice(97, 107), lat=slice(20, 30))
#print(spec_ds)
#cape_ds = xr.Dataset(coords = spec_ds.coords)
title_= ['(a)', '(b)', '(c)']
k_l,cape_l, k_l1, cape_l1= [], [], [], []
for mni in range(1, 13):
    k_npi, cape_npi = np.zeors((60))
    for yri in range(1960,2021):
        k_np1, cape_np1 = np.zeors((calendar.monthrange(yri, mni)[1]))
        for di in range(1, calendar.monthrange(yri, mni)[1]+1):
            shum_dir1, t_dir1 = os.path.join( shum_dir, str(yri)), os.path.join(t_dir, str(yri))
            q_ds,t_ds = xr.open_dataset(os.path.join(shum_dir1, 'era5.shum.%04d%02d%02d.nc' % ( yri, mni, di))),xr.open_dataset( os.path.join(t_dir1, 'era5.temp.%04d%02d%02d.nc' % (yri, mni, di)))
            t_da, q_da1 =t_ds['t'].sel( lon=slice(97, 107), lat=slice(20, 30)), q_ds['q'].sel(lon=slice(97, 107), lat=slice(20, 30))
            k_1, cape1 = calc_k(t_da, q_da1), compute_cape_fixed(t_da.plev.values / 100,t_da.values.reshape(17,41,41),q_da1.values.reshape(17,41,41))
            k_np1[di-1], cape_np1[di-1] = k_1, cape1
        k_npi[yri-1960], cape_npi[yri-1960] = np.nanmean(k_np1), np.nanmean(cape_np1)
    k_l1.append(np.nanmean(k_npi)), cape_l1.append(np.nanmean(cape_npi))
for ind4, ci in enumerate(sorted(df1['cluster'].unique())):
    cluster_dfi = df1[df1['cluster'] == ci]
    u_npi, v_npi, q_npi, z_npi, qu_npi, qv_npi = np.zeros((241,241, len(cluster_dfi))), np.zeros((241,241, len(cluster_dfi))), np.zeros((241,241, len(cluster_dfi))), \
                                                 np.zeros((241,241, len(cluster_dfi))), np.zeros((241,241, len(cluster_dfi))), np.zeros((241,241, len(cluster_dfi)))
    k_npi, cape_npi, li_npi = np.zeros((41,41, len(cluster_dfi))), np.zeros((41,41, len(cluster_dfi))), np.zeros((41,41, len(cluster_dfi)))
    k_np1, cape_np1 = np.zeros((41, 41, len(cluster_dfi))), np.zeros((41, 41, len(cluster_dfi)))
    for ind3, ri in enumerate(cluster_dfi.index):
        #print(ri)
        datei = pd.to_datetime(ri)
        yri, mni, dii = datei.year, datei.month, datei.day
        u_dir1, v_dir1, shum_dir1, z_dir1, t_dir1 = os.path.join(u_dir, str(yri)), os.path.join(v_dir, str(yri)), os.path.join(shum_dir, str(yri)), os.path.join(z_dir, str(yri)), os.path.join(t_dir, str(yri))
        u_ds, v_ds, q_ds, z_ds, t_ds = xr.open_dataset( os.path.join(u_dir1, 'era5.uwnd.%04d%02d%02d.nc' % (yri, mni, dii))), xr.open_dataset( os.path.join(v_dir1, 'era5.vwnd.%04d%02d%02d.nc' % (yri, mni, dii))), \
                                 xr.open_dataset( os.path.join(shum_dir1, 'era5.shum.%04d%02d%02d.nc' % (yri, mni, dii))), xr.open_dataset( os.path.join(z_dir1, 'era5.hgt.%04d%02d%02d.nc' % (yri, mni, dii))),\
                                    xr.open_dataset( os.path.join(t_dir1, 'era5.temp.%04d%02d%02d.nc' % (yri, mni, dii)))
        u_da, v_da, q_da, z_da, t_da, q_da1 = u_ds['u'].sel(lon=slice(70, 130), lat=slice(0, 60)), v_ds['v'].sel(lon=slice(70, 130), lat=slice(0, 60)), q_ds['q'].sel(lon=slice(70, 130), lat=slice(0, 60)), z_ds['z'].sel(lon=slice(70, 130), lat=slice(0, 60)), t_ds['t'].sel(lon=slice(97, 107), lat=slice(20, 30)), q_ds['q'].sel(lon=slice(97, 107), lat=slice(20, 30))
        u_npi[:, :, ind3], v_npi[:, :, ind3], z_npi[:,:, ind3] = u_da.sel(plev=85000).values, v_da.sel(plev=85000).values, z_da.sel(plev=85000).values/cons.g

        #cape_ds['cape'] = xr.apply_ufunc(cal_CAPE, t_da, q_da,imput_core_dims=[['plev'],['plev']], vectorize=True, output_dtypes=float)
        #cape_arr = np.zeros((241,241))
        #for i in range(241):
            #for j in range(241):
                #t_dai, q_dai = t_ds['t'].sel(lon=spec_ds.lon.values[j], lat=spec_ds.lat.values[i]), q_ds['q'].sel(lon=spec_ds.lon.values[j], lat=spec_ds.lat.values[i])
                #cape_arr[i,j] = calculate_cape_numba(t_dai.plev.values/100 , t_dai.values.reshape(17,), q_dai.values.reshape(17,))
        #print(t_da.plev.values)
        k_npi[:,:, ind3], cape_npi[:,:, ind3]= calc_k(t_da, q_da1), compute_cape_fixed(t_da.plev.values/100, t_da.values.reshape(17,41,41), q_da1.values.reshape(17,41,41))
        k_np1[:,:,ind3], cape_np1[:,:,ind3] = (calc_k(t_da, q_da1)-k_l1[mni-1])/k_l1[mni-1], (compute_cape_fixed(t_da.plev.values/100, t_da.values.reshape(17,41,41), q_da1.values.reshape(17,41,41))-cape_l1[mni-1])/cape_l1[mni-1]

        lon1, lat1 = np.meshgrid(q_da.lon, q_da.lat)
        dx, dy = cal.lat_lon_grid_deltas(lon1, lat1)
        div_q, qu_, qv_ = np.zeros((q_da.plev.shape[0], 241, 241)), np.zeros((q_da.plev.shape[0], 241, 241)), np.zeros((q_da.plev.shape[0], 241, 241))
        for ind2, pi in enumerate(q_da.plev.values):
            ui, vi, qi = u_da.sel(plev=pi).values, v_da.sel(plev=pi).values, q_da.sel(plev=pi).values
            qu, qv = ui * qi / (cons.g * 10 ** (-2)), vi * qi / (cons.g * 10 ** (-2))
            div_q[ind2, :, :] = cal.divergence(u=qu.reshape(241, 241), v=qv.reshape(241, 241), dx=dx, dy=dy)
            qu_[ind2,:,:], qv_[ind2,:,:] = qu, qv
        total_qi = np.trapezoid(div_q[::-1], q_da.plev.values[::-1] / 100, axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
        total_qu, total_qv = np.trapezoid(qu_[::-1], q_da.plev.values[::-1] / 100, axis=0)/100, np.trapezoid(qv_[::-1], q_da.plev.values[::-1] / 100, axis=0)/100
        q_npi[:, :, ind3], qu_npi[:,:,ind3], qv_npi[:,:,ind3] = total_qi, total_qu, total_qv

    ui, vi, zi = np.nanmean(u_npi, axis=2), np.nanmean(v_npi, axis=2), np.nanmean(z_npi, axis=2)
    qui, qvi, qi = np.nanmean(qu_npi, axis=2), np.nanmean(qv_npi, axis=2), np.nanmean(q_npi, axis=2)
    #print(np.min(zi), np.max(zi), np.min(qi), np.max(qi))
    ri2, ci2 = ind4 // 3, ind4 % 3
    ax2[ci2].set_xticks(np.arange(70,131,20))
    ax2[ci2].set_xticklabels(['70°E','90°E','110°E','130°E'],fontsize=8)
    if ci2 == 0:
        ax2[ci2].set_yticks(np.arange(0,61,20))
        ax2[ci2].set_yticklabels(['EQ','20°N','40°N','60°N'],fontsize=8)
    ax2[ci2].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
    ax2[ci2].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
    rect = Rectangle((97,20),10,10, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
    ax2[ci2].add_patch(rect)

    lon, lat = np.meshgrid(spec_ds.lon[::10], spec_ds.lat[::10])
    lon1, lat1 = np.meshgrid(spec_ds.lon, spec_ds.lat)
    color1 = ["#08306b", "#2171b5", "#6baed6", "#bdd7e7", "#deebf7", "#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15" ]
    #['#056eee','#069af3','#04d9ff','#6dedfd','#c6fcff','#ffe5ad','#ffd8b1','#ffb16d','#f97306','#ff5b00']#'#ffffff',
    lev = np.arange(130, 161, 3)
    quiver1 = ax2[ci2].quiver(lon,lat,ui[::10,::10],vi[::10,::10],angles='uv',pivot='tail',zorder=2,scale=100)#
    ax2[ci2].quiverkey(quiver1,0.3+0.28*ci2,0.85,8,label='8',labelpos='S',coordinates='figure',zorder=2)
    c1 = ax2[ci2].contourf(lon1,lat1,zi/10,levels=lev, zorder=1,colors=color1)
    probi = round(len(cluster_dfi)/len(df1), 2) *100
    ax2[ci2].set_title(title_[ind4]+"%d"%(probi)+"%", loc='left', fontsize=10)

    ax3[ci2].set_xticks(np.arange(70, 131, 20))
    ax3[ci2].set_xticklabels(['70°E', '90°E', '110°E', '130°E'], fontsize=8)
    if ci2 == 0:
        ax3[ci2].set_yticks(np.arange(0, 61, 20))
        ax3[ci2].set_yticklabels(['EQ', '20°N', '40°N', '60°N'], fontsize=8)
    ax3[ci2].add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
    ax3[ci2].add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
    rect1 = Rectangle((97,20),10,10, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)
    ax3[ci2].add_patch(rect1)

    color2 = ['#0066FF', '#3D87FF', '#6AA6FF', '#A3C8FF', '#D4E6FF','#FFF9A5', '#FFEE7A', '#FFE03D', '#FFD100', '#FFC000']
    lev2 = np.arange(-100, 101, 20)
    quiver2 = ax3[ci2].quiver(lon, lat, qui[::10, ::10], qvi[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=50)  #
    ax3[ci2].quiverkey(quiver2, 0.3+ 0.28 * ci2, 0.85, 3, label='3', labelpos='S', coordinates='figure', zorder=2)
    c2 = ax3[ci2].contourf(lon1, lat1, qi, levels=lev2, zorder=1, colors=color2)
    probi = round(len(cluster_dfi) / len(df1), 2) * 100
    ax3[ci2].set_title(title_[ind4]+ "%d" % (probi) + "%", loc='left', fontsize=10)

    k1, cape1, l1 = np.nanmean(k_npi, axis=2), np.nanmean(cape_npi, axis=2), np.nanmean(li_npi, axis=2)
    k2, cape2 = np.nanmean(k_np1, axis=(0,1)), np.nanmean(cape_np1, axis=(0,1))
    lon2, lat2 = np.meshgrid(spec_ds2.lon, spec_ds2.lat)
    ax4[ci2].set_xticks(np.arange(97, 108, 5))
    ax4[ci2].set_xticklabels(['97°E', '102°E', '107°E'], fontsize=8)
    if ci2 == 0:
        ax4[ci2].set_yticks(np.arange(20, 31, 5))
        ax4[ci2].set_yticklabels([ '20°N', '25°N','30°N'], fontsize=8)
    ax4[ci2].add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
    ax4[ci2].add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
    #rect2 = Rectangle((97, 20), 10, 10, edgecolor='#e50000', facecolor='none', alpha=0.5, zorder=2)
    #ax4[ri2, ci2].add_patch(rect2)

    color3 = ['#c1f80a','#d0fe1d','#b5ce08','#d0e429','#e6f2a2','#c1fd95','#aeff6e','#9af764','#5edc1f','#61de2a']
    lev3, lev4,lev5 = np.arange(0, 51, 5), np.arange(0, 2001, 100), np.arange(0,301,30)
    yn_.plot(ax=ax4[ci2],edgecolor='red',facecolor='none',zorder=2)
    c3 = ax4[ci2].contourf(lon2, lat2, k1, levels=lev3, zorder=1, cmap='YlGn')
    #if ind4 == 1:
        #c31 = ax4[ri2, ci2].contour(lon2, lat2, cape1, levels=lev4, zorder=1, colors='k', linewidths=0.8)
    #elif ind4 == 0:
    c31 = ax4[ci2].contour(lon2, lat2, cape1, levels=lev4, zorder=1, colors='k', linewidths=0.8)
    plt.clabel(c31, inline=True, fontsize=8)
    probi = round(len(cluster_dfi) / len(df1), 2) * 100
    ax4[ci2].set_title(title_[ind4] + " %d" % (probi) + "%", loc='left', fontsize=10)
fig5, ax5 = plt.subplots(figsize=(7.5,5))
position, width = [1,2,3], 0.25
box1 = ax5.boxplot(k_l,positions=[p-width/2 for p in position], widths=width, path_artist=True,boxprops=dict(facecolor='lightgreen'),showfliers=True,label='K指数')
box2 = ax5.boxplot(cape_l,positions=[p+width/2 for p in position], widths=width, path_artist=True,boxprops=dict(facecolor='grey'),showfliers=True,label='CAPE')
ax5.set_xticks(position)
ax5.set_xticklabels(['类别1', '类别2', '类别3'])
handles, labels = ax5.get_legend_handles_labels()
fig5.legend(handles,labels,loc='right', ncol=1, bbox_to_anchor=(0.96, 0.87),framealpha=0.5)#, fancybox=True, shadow=True
fig5.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/5-8.jpg', dpi=300)
plt.show()


# cb_posi = fig2.add_axes([0.92, 0.28, 0.01, 0.45])
# cbi = plt.colorbar(c1,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# cb_posi2 = fig3.add_axes([0.92, 0.28, 0.01, 0.45])
# cbi2 = plt.colorbar(c2,cax=cb_posi2,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# cb_posi3 = fig4.add_axes([0.92, 0.28, 0.01, 0.45])
# cbi3 = plt.colorbar(c3,cax=cb_posi3,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# fig2.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/1-5.jpg', dpi=300)
# fig3.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/1-6.jpg', dpi=300)
# fig4.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/YN_rain/1-7.jpg', dpi=300)
#plt.show()