import xarray as xr
import numpy as np
import datetime as dt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from cartopy.io.shapereader import Reader
from scipy.stats import pearsonr

P1 = [7.161290322580645, 6.258064516129032, 6.612903225806452, 6.32258064516129, 6.548387096774194, 6.419354838709677,
           6.806451612903226, 6.516129032258064, 6.516129032258064, 7.419354838709677, 6.451612903225806, 6.612903225806452,
           7.290322580645161, 6.709677419354839, 5.903225806451613, 6.774193548387097, 6.580645161290323, 6.774193548387097,
           6.967741935483871, 6.387096774193548, 5.419354838709677, 6.387096774193548, 6.580645161290323, 6.806451612903226,
           7.193548387096774, 6.387096774193548, 6.548387096774194, 6.193548387096774, 6.67741935483871, 6.645161290322581,
           6.709677419354839, 6.806451612903226, 5.32258064516129, 6.709677419354839, 5.903225806451613, 7.032258064516129,
           6.903225806451613, 6.193548387096774, 6.419354838709677, 6.193548387096774, 7.225806451612903, 6.483870967741936,
           6.870967741935484, 6.193548387096774, 6.870967741935484, 6.903225806451613, 6.709677419354839, 6.387096774193548,
           6.967741935483871, 6.806451612903226]


sst = xr.open_dataset("D:\\circle\\sst.mon.mean.nc")
sst = sst.sel(time=slice('1970-01-01', '2019-12-01'))
print(sst)

lat = sst.lat
lon = sst.lon

sst_5_7 = sst.sst.loc[sst.time.dt.month.isin([5,6,7])]
print(sst_5_7)
sst_5_7_value = sst_5_7.values.reshape(50,3,180,360)
print(sst_5_7_value.shape)

sst_5_7_month_mean = np.mean(sst_5_7_value, axis=(1))

sst_5_7_mean = np.mean(sst_5_7_value, axis=(0, 1))

# sst_5_7_mean = np.clip(sst_5_7_mean, -2, 30)


projection = ccrs.PlateCarree()

correlation_array = np.empty((180, 360))

# 遍历 sst_5_7_month_mean 的经度和纬度点
for i in range(180):
    for j in range(360):
        # 获取当前经度和纬度点的数据
        data_point = sst_5_7_month_mean[:, i, j]

        # 检查是否有 NaN 值，如果有，跳过计算
        if np.isnan(data_point).any():
            correlation_array[i, j] = np.nan
        else:
            # 计算与 P1 的相关系数
            correlation_array[i, j] = np.corrcoef(data_point, P1)[0, 1]



# 创建图形
fig = plt.figure(figsize=[6, 4], dpi=250)
ax1 = fig.add_subplot(111, projection=projection)

# 绘制海温数据的等值线

# plt.pcolormesh(lon, lat, sst_5_7_mean, cmap='coolwarm', shading='auto')

# contour = ax1.contourf(lon, lat, sst_5_7_mean, levels=range(2,32,2), cmap='coolwarm', linewidths=0.5, transform=ccrs.PlateCarree())
contour = ax1.contour(lon, lat, sst_5_7_mean, levels=range(2,32,2), cmap='coolwarm', linewidths=0.4, transform=ccrs.PlateCarree())

# 添加经纬度网格线和标签
ax1.set_xticks(range(-150, 210, 30), crs=ccrs.PlateCarree())
ax1.set_yticks(range(-90, 91, 30), crs=ccrs.PlateCarree())
ax1.xaxis.set_major_formatter(plt.FixedFormatter(['210°W', '240°W', '270°W', '300°W', '330°W','0°', '30°E', '60°E', '90°E', '120°E', '150°E', '180°']))
ax1.yaxis.set_major_formatter(plt.FixedFormatter(['90°N', '60°N', '30°N', '0°', '30°S', '60°S', '90°S']))
cbar = plt.colorbar(contour, orientation='vertical')

c11 = ax1.contourf(lon, lat, correlation_array, extend='both', transform=ccrs.PlateCarree(), zorder=0, colors=['cyan', 'w', 'orange'],
                   levels=[-1, -0.270, 0.270, 1])

# 添加海岸线和其它地理特征
ax1.add_feature(cfeature.COASTLINE,linewidth=0.7)
ax1.add_geometries(Reader('D:/pyEOF_Wang/shps/Export_Output.shp').geometries(), ccrs.PlateCarree(),
                       facecolor='none',
                       edgecolor='purple',
                       linewidth=0.4)
# ax1.add_feature(cfeature.BORDERS, linestyle=':')
# ax1.add_feature(cfeature.LAND, color='lightgray')
# ax1.add_feature(cfeature.OCEAN, color='lightblue')

# 设置图标题
# plt.title("多年各月平均海温")
cbar.set_label("Sea Surface Temperature (SST) [°C]",fontsize=5)
plt.tick_params(labelsize=4,width=0.5,size=3)
cbar.ax.tick_params(labelsize=4,width=0.5,size=3)  # 设置colorbar的刻度大小为12
# 显示图形
plt.show()