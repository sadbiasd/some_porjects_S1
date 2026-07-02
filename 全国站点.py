import pandas as pd
import matplotlib.pyplot as plt
import datetime
import numpy as np
from scipy.stats import pearsonr
from shapely.geometry import box
import geopandas as gpd
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from cartopy.mpl.ticker import (LongitudeFormatter, LatitudeFormatter, )
import matplotlib as mpl
mpl.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

dq = ['沈阳', '长春', '哈尔滨', '北京', '天津', '呼和浩特','银川','太原','石家庄','济南','郑州','西安','武汉','南京','合肥','上海','长沙','南昌','杭州','福州','广州','台北','海口','南宁','重庆','昆明','贵阳','成都','兰州','西宁','拉萨','乌鲁木齐','香港','澳门']
wd = [41.796768,43.886841,45.756966,39.904987,39.125595,40.84149,38.48644,37.857014,38.045475,36.675808,34.757977,34.263161,30.584354,32.041546,31.861191,31.231707,28.19409,28.676493,30.287458,26.075302,23.125177,25.030724,20.04422,22.82402,29.533155,25.040609,26.578342,30.659462,36.06138,36.61729,29.64415,43.82663,22.27534,22.19875]
jd = [123.429092,125.324501,126.642464,116.405289,117.190186,111.75199,106.23248,112.549248,114.502464,117.000923,113.665413,108.948021,114.298569,118.76741,117.283043,121.472641,112.982277,115.892151,120.15358,119.306236,113.28064,121.520076,110.19989,108.320007,106.504959,102.71225,106.713478,104.065735,103.83417,101.77782,91.1145,87.61688,114.16546,113.54913]

data = {
    '城市': dq,
    '纬度': wd,
    '经度': jd
}
city = pd.DataFrame(data)
print(city)

sta_840 = pd.read_csv('D:/pythonProject5/840站.csv')
max_lon_idx = sta_840['lon'].idxmax()
sta_840.drop(max_lon_idx, inplace=True)
print(sta_840)
geo = gpd.points_from_xy(sta_840['lon'], sta_840['lat'])
gdf_sta = gpd.GeoDataFrame(sta_840, geometry = geo)
shp_ = gpd.read_file('D:/pythonProject5/国家基础地理信息系统数据/国家基础地理信息系统数据/国界与省界/bou2_4p.shp')
b_box = box(117,28,120,31)
# 将矩形转换为 GeoDataFrame
gdf_box = gpd.GeoDataFrame([1], geometry=[b_box], crs=shp_.crs)

# 筛选在这个矩形框内的站点
stations_in_box = gdf_sta[gdf_sta.geometry.within(b_box)]
# 将矩形转换为 GeoDataFrame
gdf_box = gpd.GeoDataFrame([1], geometry=[b_box], crs=shp_.crs)
# 筛选在这个矩形框内的站点
stations_in_box = gdf_sta[gdf_sta.geometry.within(b_box)]
# 导出这些站点信息到 CSV 文件
stations_in_box[['station', 'lat', 'lon']].to_csv('stat28_31.csv', index=False)
map = ccrs.PlateCarree()
fig = plt.figure(figsize=(8 * 1, 6 * 1), dpi=350)
ax = fig.add_subplot(1, 1, 1, projection=map)
ax.set_extent([70, 140, 15, 55])
# 绘制矩形框
gdf_box.plot(ax=ax, color='none', edgecolor='red', linewidth=0.5)

ax.add_geometries(Reader('D:/pythonProject5/国家基础地理信息系统数据/国家基础地理信息系统数据/国界与省界/bou2_4p.shp').geometries(), ccrs.PlateCarree(), facecolor='none',
                  edgecolor='purple',
                  linewidth=0.3)


ax.set_xticks(range(70, 150, 10), crs=ccrs.PlateCarree())  # 添加经纬度
ax.set_yticks(range(15, 56, 10), crs=ccrs.PlateCarree())

lon_formatter = LongitudeFormatter()
lat_formatter = LatitudeFormatter()
ax.xaxis.set_major_formatter(lon_formatter)
ax.yaxis.set_major_formatter(lat_formatter)
plt.ylim(15, 55)

scatter1 = ax.scatter(city['经度'], city['纬度'], s=3, color='red', transform=ccrs.PlateCarree(), zorder=5)
scatter2 = ax.scatter(sta_840['lon'], sta_840['lat'], s=0.4, color='k', transform=ccrs.PlateCarree(), zorder=5)

for idx, row in city.iterrows():
    ax.text(
        row['经度'],  # 经度偏移量，防止文字覆盖在点上
        row['纬度'] + 0.5,  # 纬度偏移量
        row['城市'],
        fontsize=3,
        transform=ccrs.PlateCarree(),
        zorder=6
    )

plt.savefig('D:/pythonProject5/28-31N.png', bbox_inches='tight',dpi=500)
plt.show()


#df_sta = pd.read_csv('D:/pythonProject5/stations_in_box.csv',header=0,index_col=None)