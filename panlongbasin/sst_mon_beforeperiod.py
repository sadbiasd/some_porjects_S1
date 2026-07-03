import xarray as xr
import numpy as np
import pandas as pd
import os
import datetime as dt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as ima
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
from cartopy.io.shapereader import Reader
from scipy import stats,signal

#可能多个python版本导致，需要netcdf4路径
import sys
sys.path.append(r'C:\ProgramData\anaconda3\Lib\site-packages')
# l=sys.path

sst = xr.open_dataset(r'D:\\sst.mon.mean.nc')

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
months=[u'1月',u'2月',u'3月',u'4月',u'5月',u'6月',u'7月',u'8月',u'9月',u'10月',u'11月',u'12月']
# stn=[u'60402600-蔡家村',u'60403500-昆明',u'60403590-中和',u'60405200-七星桥',u'80103800-高古马']
# dir = os.path.join(os.getcwd(), './rain/')
# for stname in stn:
#     path=dir+stname+'.csv'

def cor_before():
    df = pd.read_csv(path,index_col='year')
    df=df.fillna(0)
    star_year=1960
    star_year_1=star_year-1

    fig = plt.figure(figsize=(10,8.5))
    gs = gridspec.GridSpec(4, 3, bottom=0.1, top=0.9, hspace=0.05)
    levels = [-1, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.1, 0.1, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    fig_order = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l']
    i=3
    im=months[i]
    for i2 in range(11,-1,-1):
        num=(i+i2) % 12+1
        n=(i+i2)%12
        print(num,n)
    # start_time='%d'%(star_year_1)+'%d'%(i)+'-01'
        if num < i+1 :
            start_time=dt.datetime.strptime('%d'%(star_year)+'-%d'%(num)+'-01',"%Y-%m-%d")
        # print(start_time)
        # st_i = sst.sst.loc[sst.time.dt.month.isin([i+1])]
            lat = sst.lat
            lon = sst.lon
            lon1,lat1=np.meshgrid(lon,lat)
            # if n>1:
            last_time=dt.datetime.strptime('2022'+'-%d'%(num)+'-01',"%Y-%m-%d")#2021-12-01
        # print(last_time)
            sst1 = sst.sel(time=slice(start_time, last_time))
            # print(sst1.values())
            years=2022-int(star_year)+1
            # print(sst1)
            prec_mon=df[im][31:]
            # prec_detrended = signal.detrend(prec_mon)

            sst_i = sst1.sst.loc[sst1.time.dt.month.isin(num)]
            sst_month1 = sst_i.values.reshape(years,1,180,360)
            sst_mon = np.mean(sst_month1, axis=1)

            projection = ccrs.PlateCarree(central_longitude=180)

            correlation_array = np.empty((len(lat), len(lon)))
            p_values = np.zeros((len(lat), len(lon)))
            p_values_1 = np.full_like(p_values, np.nan)
        # 遍历 sst_5_7_month_mean 的经度和纬度点
            for i1 in range(len(lat)):
                for j in range(len(lon)):
                    # 获取当前经度和纬度点的数据
                    data_point = sst_mon[:, i1, j]
                    # print(data_point)

                    # 检查是否有 NaN 值，如果有，跳过计算
                    if np.isnan(data_point).any():
                        correlation_array[i1, j] = np.nan
                        p_values[i1, j] = np.nan
                    else:
                        # 计算与 P1 的相关系数
                        # sst_data_detrended = signal.detrend(data_point)
                        correlation_array[i1, j], p_values[i1, j] = stats.pearsonr(data_point, prec_mon)
                        if p_values[i1, j] <= 0.05:
                            p_values_1[i1, j] = p_values[i1, j] #correlation_array[i,j]
            new_correlation = np.zeros_like(correlation_array)  # 创建一个与原数组大小相同的全零数组
            for i3 in range(correlation_array.shape[0]):  # 对每一行进行滚动操作
                new_correlation[i3] = np.roll(correlation_array[i3], 180)
         # 创建图形
            # fig = plt.figure(figsize=(4, 3), dpi=250)
            ax = plt.subplot(gs[(11-i2 )// 3, (11-i2 ) % 3],projection=projection)
                # ax1 = fig.add_subplot(111, projection=projection)
           # 添加经纬度网格线和标签
            ax.set_xticks(range(-180, 181, 60), crs=ccrs.PlateCarree(central_longitude=180))
            ax.set_yticks(range(-90, 91, 40), crs=ccrs.PlateCarree())
            ax.xaxis.set_major_formatter(plt.FixedFormatter(['0°', '60°E', '120°E', '180°', '120°W', '60°W', '0°']))
            ax.yaxis.set_major_formatter(plt.FixedFormatter(['80°N', '40°N', '0°', '40°S', '80°S']))
                # cbar = plt.colorbar(contour, orientation='vertical')
            con=ax.contourf(lon1, lat1, correlation_array, extend='neither', transform=ccrs.PlateCarree(), zorder=0, cmap=plt.get_cmap('coolwarm'),
                           levels=np.arange(-0.5,0.51,0.1))
            c1b = ax.contourf(lon1, lat1, p_values_1, levels=[0, 0.01], zorder=1, hatches=['...'], colors="none",linwidths=0.5,
                               transform=ccrs.PlateCarree())
            ax.coastlines()
            ax.add_feature(cfeature.LAND, color='white', edgecolor='black')
            plt.tick_params(labelsize=5,width=0.5,size=3)
                # cbar.ax.tick_params(labelsize=4,width=0.5,size=3)  # 设置colorbar的刻度大小为12
                # 显示图形
                # plt.savefig('%d月.png'%(i))
            ax.set_title('(%s)推前%s'%(fig_order[11-i2],months[11-i2]), fontsize=5, loc='left')
                # plt.axis('off')

        else:
            start_time = dt.datetime.strptime('%d' % (star_year_1) + '-%d' % (num) + '-01', "%Y-%m-%d")
            # print(start_time)
            # st_i = sst.sst.loc[sst.time.dt.month.isin([i+1])]
            lat = sst.lat
            lon = sst.lon
            lon1,lat1=np.meshgrid(lon,lat)
            # if n>1:
            last_time = dt.datetime.strptime('2021' + '-%d' % (num) + '-01', "%Y-%m-%d")  # 2021-12-01
            # print(last_time)
            sst1 = sst.sel(time=slice(start_time, last_time))
            # print(sst1.values())
            years = 2022 - int(star_year_1)
            # print(sst1)
            prec_mon = df[im][31:]
            sst_i = sst1.sst.loc[sst1.time.dt.month.isin(num)]
            sst_month1 = sst_i.values.reshape(years, 1, 180, 360)

            sst_mon = np.mean(sst_month1, axis=1)

            projection = ccrs.PlateCarree(central_longitude=180)

            correlation_array = np.empty((len(lat), len(lon)))
            p_values = np.zeros((len(lat), len(lon)))
            p_values_1 = np.full_like(p_values, np.nan)
            # 遍历 sst_5_7_month_mean 的经度和纬度点
            for i1 in range(len(lat)):
                for j in range(len(lon)):
                    # 获取当前经度和纬度点的数据
                    data_point = sst_mon[:, i1, j]
                    # print(data_point)

                    # 检查是否有 NaN 值，如果有，跳过计算
                    if np.isnan(data_point).any():
                        correlation_array[i1, j] = np.nan
                        p_values[i1, j] = np.nan
                    else:
                        # 计算与 P1 的相关系数
                        correlation_array[i1, j], p_values[i1,j] = stats.pearsonr(data_point, prec_mon)  # [0, 1]
                        if p_values[i1, j] <= 0.05:
                            p_values_1[i1, j] = p_values[i1, j]  # correlation_array[i,j]
            new_correlation = np.zeros_like(correlation_array)  # 创建一个与原数组大小相同的全零数组
            for i3 in range(correlation_array.shape[0]):  # 对每一行进行滚动操作
                new_correlation[i3] = np.roll(correlation_array[i3], 180)
                         # print(correlation_array)

            # 创建图形
            # fig = plt.figure(figsize=(4, 3), dpi=250)
            ax = plt.subplot(gs[(11-i2 ) // 3, (11-i2 ) % 3], projection=projection)
            # ax1 = fig.add_subplot(111, projection=projection)
            # 添加经纬度网格线和标签
            ax.set_xticks(range(-180, 181, 60), crs=ccrs.PlateCarree(central_longitude=180))
            ax.set_yticks(range(-90, 91, 40), crs=ccrs.PlateCarree())
            ax.xaxis.set_major_formatter(plt.FixedFormatter(['0°', '60°E', '120°E', '180°', '120°W', '60°W', '0°']))
            ax.yaxis.set_major_formatter(plt.FixedFormatter(['80°N', '40°N', '0°', '40°S', '80°S']))
            # cbar = plt.colorbar(contour, orientation='vertical')
            con=ax.contourf(lon1, lat1, correlation_array, extend='neither', transform=ccrs.PlateCarree(), zorder=0,
                        cmap=plt.get_cmap('coolwarm'),
                        levels=np.arange(-0.5,0.51,0.1))#cmap=plt.get_cmap('coolwarm')
            c1b = ax.contourf(lon1, lat1, p_values_1, levels=[0, 0.05], zorder=1, hatches=['...'], colors="none",linwidths=0.5,
                              transform=ccrs.PlateCarree())
            ax.coastlines()
            ax.add_feature(cfeature.LAND, color='white', edgecolor='black')
            plt.tick_params(labelsize=5, width=0.5, size=3)
            # cbar.ax.tick_params(labelsize=4,width=0.5,size=3)  # 设置colorbar的刻度大小为12
            # 显示图形
            # plt.savefig('%d月.png'%(i))
            ax.set_title('(%s)推前%s'%(fig_order[11-i2],months[11-i2]), fontsize=5, loc='left')
            # plt.axis('off')

    cbar_ax = fig.add_axes([0.25, 0.05, 0.6, 0.02])
    cbar = plt.colorbar(con, cax=cbar_ax, orientation='horizontal', extend='neither')
    cbar.ax.tick_params(labelsize=5)
    plt.tight_layout()
    plt.suptitle('昆明%s平均降水与前期海温相关系数分布'%(months[i]), fontsize=12,y=0.95)
    plt.savefig('昆明%s平均降水与前期海温相关系数分布1.jpg' % (months[i]),dpi=250)

path=r'./昆明降水.csv'
# for i,im in enumerate(months):
cor_before()




# sheet_names=[u'蔡家村降雨年月值',u'昆明降雨年月值',u'中和降雨年月值',u'七星桥降雨年月值',u'高古马降雨年月值']
# plt.savefig(u'%s站%d月平均降水与前期海温相关系数分布.jpg' % (stname[9:],months[i]))