import xarray as xr
import numpy as np
import pandas as pd
import os
import datetime as dt
import cartopy.crs as ccrs
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from cartopy.io.shapereader import Reader
from scipy import stats,signal
import sys



#可能多个python版本导致，需要netcdf4路径

sys.path.append(r'C:\ProgramData\anaconda3\Lib\site-packages')
# l=sys.path

# #解决warning: UserWarning: Workbook contains no default style, apply openpyxl's default
# import warnings
# warnings.simplefilter('ignore')
# import msoffcrypto   # 读取加密的Excel文件
# import io            # 将文件写入到内存中
# import chardet
# 定义一个函数，用来导入Excel文件，并将获取的dataFrame数据结构返回
# def read_excel(path, sheet_name, title, header, password=''):
    # sy=[u'年份',u'1月',u'2月',u'3月',u'4月',u'5月',u'6月',u'7月',u'8月',u'9月',u'10月',u'11月',u'12月']
    # decrypted = io.BytesIO()   # 用来后来将读取到的Excel文件解密之后写入内存中。
    # try:
    # with open(path, 'rb',encoding='utf-16be') as f:   # 用上下文将文件打开

        # data=f.read()
        # result=chardet.detect(f.read())
        # encoding=result['encoding']
        # print(encoding)
            # 判断Excel文件是否加密，未加密直接pandas读取，加密的就先解密到内存中然后pandas读取。
        # if not msoffcrypto.olefile.isOleFile(f):   # mscoffcrypto有可以判断文件是否加密的功能。
        #     df = pd.read_excel(f, sheet_name, header=header,engine='xlrd')#.decode('utf-8')
        #     # logging.info("{title}文件读取成功".format(title=title))
        # else:
        #     xlf = msoffcrypto.OfficeFile(f)   # 用msoffcrypto打开加密文件，未加密文件用这个打开会报错
        #     xlf.load_key(password=password)   # 传入文件的密码
        #     xlf.decrypt(decrypted)            # 将文件解密并保存到内存中，定义descrypted为io.BytesIO() ，这是msoffcrypto常用方法。
            # print('xlf.decrypt(decrypted)',decrypted)

    # except Exception as e:   # 如果文件打开失败，则将报错信息记录到日志中，并向管理员发送邮件。
    #     # error_msg = "Excel文件{title}打开失败，请检查文件路径及权限。".format(title=title)
    #     return
#     return df,prec_year
#
def cor():
    df = pd.read_csv(path,index_col='year')
    df = df.fillna(0)
    prec_year = df.mean(axis=1)[31:].values
    # print(prec_year)
    star_year = 1960#df.index.min()

    sst = xr.open_dataset(r'D:\\sst.mon.mean.nc')
    sst1 = sst.sel(time=slice('%d'%(star_year)+'-01-01', '2022-12-01'))
    years=2022-int(star_year)+1
    # print(sst1)

    lat = sst.lat
    lon = sst.lon
    lat_val=lat.values
    lon_val=lon.values
    lon1, lat1 = np.meshgrid(lon, lat)
    # print(lon_val,lat_val)
    # sst_year = sst.sst.loc[sst.time.dt.month.isin(range(1,13))]
    # print(sst_year)
    # sst_per_year = sst.values.reshape(94,12,180,360)
    # print(sst_per_year.shape)

    sst_month = sst1.sst.loc[sst1.time.dt.month.isin(range(1,13))]
    sst_month1 = sst_month.values.reshape(years,12,180,360)

    sst_year_mean = np.mean(sst_month1, axis=1)
    # sst_month2=sst_month1[1].delete
    # sst_year=sst_month2.insert(sst_year_mean)
    # print(sst_year_mean.shape)

    sst_year_mean1 = np.mean(sst_month1, axis=(0,1))

    projection = ccrs.PlateCarree(central_longitude=180)
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    # 创建图形
    fig = plt.figure(figsize=(6, 4), dpi=250)
    ax1 = fig.add_subplot(111, projection=projection)
    levels=[-1, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.1, 0.1, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]

    # 使用线性回归模型进行趋势拟合
    # sst_coef = np.polyfit(sst_year_mean[0],sst_year_mean[0], 1)  # 拟合一阶线性模型
    # prec_coef = np.polyfit(prec_year, prec_year, 1)

    # 去除海温和降水的趋势
    prec_detrended = signal.detrend(prec_year)

    correlation_array = np.empty((len(lat), len(lon)))
    p_values = np.zeros((len(lat), len(lon)))
    p_values_1  =np.full_like(p_values,np.nan)
    # 遍历 sst_5_7_month_mean 的经度和纬度点
    for i in range(len(lat)):#len(lat_val)
        for j in range(len(lon)):#len(lon_val)
            # 获取当前经度和纬度点的数据
            data_point=sst_year_mean[:,i,j]
            if np.isnan(data_point).any():
                correlation_array[i, j] = np.nan
                p_values[i, j] = np.nan
            # 检查是否有 NaN 值，如果有，跳过计算
            else:
                sst_data_detrended = signal.detrend(data_point)
                correlation_array[i, j] , p_values[i,j] = stats.pearsonr(data_point, prec_year)
                if p_values[i,j] <= 0.05:
                    p_values_1[i,j] = p_values[i,j]
                    # ax1.scatter(lon_val[j]-180, lat_val[i], marker='o', s=1, color='r', zorder=1)
                    # correlation_array[i,j]=np.nan
    # print(correlation_array.shape)
    new_correlation = np.zeros_like(correlation_array)  # 创建一个与原数组大小相同的全零数组
    for i in range(correlation_array.shape[0]):  # 对每一行进行滚动操作
        new_correlation[i] = np.roll(correlation_array[i], 180)
    # t = stats.t.ppf(0.975, years-2)
    # threshold = t / np.sqrt(years-2 + t ** 2)
    # for i in range()

    con = ax1.contourf(lon1, lat1, new_correlation, extend='neither',
                       transform=ccrs.PlateCarree(central_longitude=180),
                       zorder=0,cmap=plt.get_cmap('coolwarm'),
                       levels=np.arange(-0.5, 0.51, 0.1))
    c1b = ax1.contourf(lon1, lat1, p_values_1, levels=[0, 0.05], zorder=1, hatches=['...'],
                       colors="none",transform=ccrs.PlateCarree())
    fig.subplots_adjust(top=0.90, bottom=0.1, left=0.05,right=0.95)
    # 添加经纬度网格线和标签
    ax1.set_xticks(range(-180, 181, 60), crs=ccrs.PlateCarree(central_longitude=180))
    ax1.set_yticks(range(-90, 91, 30), crs=ccrs.PlateCarree())
    ax1.xaxis.set_major_formatter(plt.FixedFormatter(['0°', '60°E', '120°E', '180°', '120°W', '60°W', '0°']))
    ax1.yaxis.set_major_formatter(plt.FixedFormatter(['90°S', '60°S', '30°S', '0°', '30°N', '60°N', '90°N']))

    # 添加海岸线和其它地理特征
    ax1.coastlines()
    ax1.add_feature(cfeature.LAND,color='white', edgecolor='black')

    # 设置图标题
    plt.suptitle('昆明年降水与海温相关系数分布图',fontsize=10,y=0.95)
    plt.tick_params(labelsize=6,width=0.5,size=3)
    # divider = make_axes_locatable(ax1)
    # cax = divider.append_axes("bottom", size="5%", pad=0.3,projection='rectilinear')
    # cmp=mpl.colors.ListedColormap('coolwarm')
    # norm = mpl.colors.BoundaryNorm([-1,-0.6,-0.2,0.2,0.6,1],cmp.N)
    cbar_ax = fig.add_axes([0.2, 0.04, 0.6, 0.045])
    cbar=plt.colorbar(con,orientation='horizontal',cax=cbar_ax,extend='neither')
    cbar.ax.tick_params(labelsize=6)  # 设置colorbar的刻度大小为12
    # plt.show()



path=os.path.join(os.getcwd(),'./昆明降水.csv')
cor()
plt.savefig('全昆明年降水与同期海温相关系数分布2.jpg')


# stn=[u'60402600-蔡家村',u'60403500-昆明',u'60403590-中和',u'60405200-七星桥',u'80103800-高古马']
# dir = os.path.join(os.getcwd(), './rain/')
# for stname in stn:
#     path=dir+stname+'.csv'
#     cor()
#     plt.title("%s年平均降水与海温的相关系数分布"%(stname[9:]))
#     plt.savefig(u'%s站年降水与同期海温相关系数分布.jpg' % (stname[9:]))




