# -*- coding：utf-8 -*-
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import geopandas as gpd
import seaborn as sns
import pycwt as wavelet
import pywt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from shapely.geometry import Point, Polygon
from scipy.stats import linregress,pearsonr
from matplotlib.colors import ListedColormap
import calendar
from scipy.spatial import Voronoi
import matplotlib
matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['image.aspect'] = 'auto'  # 自动调整宽高比
plt.rcParams['image.interpolation'] = 'nearest'
plt.rcParams['image.origin'] = 'lower'

runoff = pd.read_excel('三峡设计来水资料统计1.xlsx', sheet_name='三峡天然逐月流量', usecols=['日期','流量'])
runoff['date'] = pd.to_datetime(runoff['日期'])
runoff['year'] = runoff['date'].dt.year
runoff['mnth'] = runoff['date'].dt.month
fig1, ax1 = plt.subplots(1,1, figsize=(36,8))
#ax1[1,1].axis('off')
mnl = [4,5,6]#[4,5,6],
t_l = ['(a) April', '(b) May', '(c) June']#'(a) 四-六月',
ato_df = pd.read_csv('1_M_Atm_Nc.dat', sep=',',index_col=0)
oce_df = pd.read_csv('2_M_Oce_Er.dat', sep=',',index_col=0)
ex_df = pd.read_csv('3_M_Ext.dat', sep=',',index_col=0)

ato_df.index = pd.to_datetime(ato_df.index.astype(str), format="%Y%m")
ato_df['yr'], ato_df['mn'] = ato_df.index.year, ato_df.index.month
oce_df.index = pd.to_datetime(oce_df.index.astype(str), format="%Y%m")
oce_df['yr'], oce_df['mn'] = oce_df.index.year, oce_df.index.month
ex_df.index = pd.to_datetime(ex_df.index.astype(str), format="%Y%m")
ex_df['yr'], ex_df['mn'] = ex_df.index.year, ex_df.index.month
cor_np, p_np = np.zeros((36,130)), np.zeros((36,130))
cnt = 0
for indm,mni in enumerate(mnl):
    filter_run = runoff[runoff['mnth'].isin([mni])]
    #grouped_run = filter_run.groupby('year').mean().reset_index()
    yr_l, yr_l1 = [_ for _ in range(1960,2020)], [_ for _ in range(1959,2019)]
    filter_run1 = filter_run[filter_run['year'].isin(yr_l)]
    ri, ci = indm // 2, indm % 2

    for i in range(11,-1, -1):
        if i <= mni:
            mni2 = mni - i + 1
            filter_ato, filter_oce, filter_ex = ato_df[ato_df['mn'].isin([mni2])], oce_df[oce_df['mn'].isin([mni2])], ex_df[ex_df['mn'].isin([mni2])]
            filter_ato1, filter_oce1, filter_ex1 = filter_ato[filter_ato['yr'].isin(yr_l)], filter_oce[filter_oce['yr'].isin(yr_l)], filter_ex[filter_ex['yr'].isin(yr_l)]
        else:
            mni2 = mni - i + 12
            filter_ato, filter_oce, filter_ex = ato_df[ato_df['mn'].isin([mni2])], oce_df[oce_df['mn'].isin([mni2])], ex_df[ex_df['mn'].isin([mni2])]
            filter_ato1, filter_oce1, filter_ex1 = filter_ato[filter_ato['yr'].isin(yr_l1)], filter_oce[filter_oce['yr'].isin(yr_l1)], filter_ex[filter_ex['yr'].isin(yr_l1)]
        filter_index_l = [filter_ato1, filter_oce1, filter_ex1]
        cnt1 = 0
        for filteri in filter_index_l:
            for coli in filteri.columns:
                if coli not in ['yr','mn']:
                    #print(len(filter_run1['流量']), len(filteri[coli]))
                    cori, pi = pearsonr(filter_run1['流量'], filteri[coli])

                    cor_np[cnt, cnt1], p_np[cnt, cnt1] = cori, pi
                    cnt1 += 1
        cnt += 1
print(np.nanmax(cor_np), np.nanmin(cor_np))
# # 绘制热力图
# # 定义一个自定义的颜色列表
# custom_colors = ['#0000FF', '#4C88FF',  '#FFFFFF','#FF4C4C', '#FF0000']  # 红色到白色再到蓝色  '#069af3','#7bc8f6',  '#fe828c', '#ff6163'
# # 创建一个 ListedColormap 对象
# custom_cmap = ListedColormap(custom_colors)
# mask = p_np <= 0.1
# sns.heatmap(cor_np,mask=mask,cmap='coolwarm',vmin=-0.5, vmax=0.5,annot=False,center=0,square=True,cbar_kws={"shrink": .5, "aspect": 20, 'pad':0.015}, cbar=True, ax=ax1)#,fmt=fmt linewidths=.5,
# # 获取 colorbar
# cbar = ax1.collections[0].colorbar
# # 设置刻度值位置：colorbar 刻度值设置为色带的分界线
# cbar.set_ticks(np.linspace(-0.5, 0.5, num=11))  # 让刻度值从-1到1，等间隔设置
# ax1.set_xticks(np.arange(0,130,10))
# ax1.set_xticklabels([_ for _ in range(1,131,10)])
# ax1.set_yticks([5,17,29])
# ax1.set_yticklabels(['4月','5月','6月'])
# ax1.tick_params(axis='y', length=0)
# ax1.axhline(11, color='grey', linewidth=1)
# ax1.axhline(23, color='grey', linewidth=1)
# ax1.axvline(87, color='k', linewidth=1)
# ax1.axvline(113, color='k', linewidth=1)
# ax1.set_xlabel('环流指数',fontsize=14)
# ax1.set_ylabel('月份',fontsize=14)

fig2, ax2 = plt.subplots(2,2,figsize=(12,10))
#plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax2[1,1].axis('off')
# cwt
for indm,mni in enumerate(mnl):
    filter_run = runoff[runoff['mnth'].isin([mni])]
    #grouped_run = filter_run.groupby('year').mean().reset_index()
    yr_l = [_ for _ in range(1960,2020)]
    filter_run1 = filter_run[filter_run['year'].isin(yr_l)]
    #print(filter_run1)
    ri, ci = indm // 2, indm % 2
    filter_oce = oce_df[oce_df['mn'].isin([mni-1])]
    filter_oce1 = filter_oce[filter_oce['yr'].isin(yr_l)]
    
    t = np.linspace(0,60,60, endpoint=True)
    # 标准化数据
    olr_norm = (filter_oce1['17'] - filter_oce1['17'].mean()) /filter_oce1['17'].std()
    runoff_norm = (filter_run1['流量'] - filter_run1['流量'].mean()) / filter_run1['流量'].std()
    #print(olr_norm, runoff_norm)
    # 转换为numpy数组
    olr_series = olr_norm.values.squeeze()
    runoff_series = runoff_norm.values.squeeze()
    time = np.arange(1,32)
    print(olr_series, runoff_series)
    # 小波参数设置
    mother = wavelet.Morlet(6)  # 选择Morlet小波
    dj = 0.25  # 尺度间隔
    s0 = 2*1 # 最小尺度(2个月)
    J = int(np.log2(60/s0) / dj)#7 / dj  # 最大尺度(7年)

    # # 对OLR进行小波变换
    # olr_wave, olr_scale, olr_freq, olr_coh, olr_fft, olr_fft_freq = wavelet.cwt(olr_series, 1 / 12, dj, s0, J, mother)
    #
    # # 对径流进行小波变换
    # runoff_wave, runoff_scale, runoff_freq, runoff_coh, runoff_fft, runoff_fft_freq = wavelet.cwt(runoff_series, 1 / 12, dj, s0, J, wavelet=mother)
    # 4. 计算小波变换
    Wx, sj, freq, coi, _, _ = wavelet.cwt(olr_series, 1, dj, s0, J, mother)
    Wy, sj, freq, coi, _, _ = wavelet.cwt(runoff_series, 1, dj, s0, J, mother)
    # Wx, freq_x =  pywt.cwt(olr_series, time, 'morl')
    # Wy, freq_y =  pywt.cwt(olr_series, time, 'morl')
    # freq = freq_x
    # # 5. 计算交叉小波变换(XWT)和小波相干性(WTC)
    Wxy = Wx * np.conj(Wy)  # 交叉小波谱
    xwt_power = np.abs(Wxy)  # 交叉小波功率
    WCOH = np.abs(Wxy) ** 2 / (np.abs(Wx) ** 2 * np.abs(Wy) ** 2)  # 小波相干性
    #print(Wxy)

    # 计算交叉小波相位
    phase = np.angle(Wxy)
    # # 方法1：基于红噪声背景的显著性检验（需自行实现）
    # def significance_test(Wx, scales, n_surrogates=100):
    # #"""蒙特卡洛模拟生成显著性水平"""
    #     surrogates = np.random.randn(n_surrogates, len(scales), len(t))
    #     sig_level = np.percentile(np.abs(surrogates), 90, axis=0)
    #     return sig_level
    #
    # sig95 = significance_test(Wx, time)  # 示例（需完善）
    # #WCOH[np.abs(Wxy) < sig95] = np.nan     # 过滤不显著区域
    # 6. 计算显著性水平
    n = len(runoff_series)
    signif_tuple = wavelet.significance(1.0, 1, sj, 0, 0.72,
                                 significance_level=0.9,
                                 wavelet=mother)
    #检查signif的类型并正确处理
    if isinstance(signif_tuple, tuple):
    #通常第一个元素是我们需要的显著性水平数组
       signif = np.array(signif_tuple[0])
    else:
       signif = np.array(signif_tuple)

    #确保signif是一维数组
    signif = signif.ravel()
    print(signif)
    sig951 = np.ones([1,n]) * signif[:, None]
    sig95 = np.abs(Wxy) / sig951
    # 计算小波相干和相位差
    # WCT, aWCT, scales, coi= wavelet.xwt( olr_series, runoff_series, 1 / 12, dj, s0, J, wavelet=mother)
    # freqs = 1 / scales
    #
    # # # 计算显著性水平
    # # n = len(olr_series)
    # # sig = wavelet.significance(0.5, n, dj, s0, J, mother)[0][:, np.newaxis]
    # # sig95 = np.ones([1, n]) * sig
    # # sig95 = sig95.T
    #
    # # 转换为周期(年)
    # aci = ax2[ri,ci].contourf(time, np.log2(scales), np.abs(WCT) ** 2,  levels=np.linspace(0, 3, 11),cmap='RdBu_r')#
    #
    # aci2 = ax2[ri,ci].contour(time, np.log2(scales), np.abs(WCT) ** 2, levels=[0.5], colors='k')
    # min_length = min(len(time), len(coi))
    # ax2[ri, ci].fill_between(
    #     time[:min_length],
    #     np.log2(coi[:min_length]),
    #     np.log2(scales).max(),
    #     color='white',
    #     alpha=0.5
    # )
    # ax2[ri,ci].set_yscale('log')
    # yticks = float(2 ** np.arange(np.ceil(np.log2(scales.min())), np.ceil(np.log2(scales.max()))))
    # ax2[ri,ci].set_yticks(np.log2(yticks), yticks)
    # ax2[ri,ci].set_ylim([np.log2(scales).min(), np.log2(scales).max()])
    # 绘制小波相干性
    im = ax2[ri, ci].contourf(t, 1 / freq, np.abs(Wxy), levels=[0, 1/8,1/4,1/2,1,2,4,8], cmap='RdBu_r')
    #ax2[ri, ci].contour(t, 1/freq, WCOH, levels=np.linspace(sig95.min(),sig95.max(),5), colors='k', linewidths=1,zorder=2)
    #ax2[ri, ci].colorbar(im, label='Coherence')

    # 绘制显著性轮廓
    ax2[ri, ci].contour(t, 1 / freq, sig95, [-99, 1], colors='k', linewidths=2)

    # 添加相位箭头(每10个时间点和5个尺度点画一个箭头)
    arrow_step = 1
    scale_step = 1
    for i in range(0, 60, arrow_step):
       for j in range(0, len(freq), scale_step):
           dx = np.cos(phase[j, i])
           dy = np.sin(phase[j, i])
           ax2[ri, ci].arrow(t[i], 1 / freq[j], dx * 0.1, dy * 0.1 / freq[j],
                     head_width=0.01, head_length=0.02, fc='k', ec='k')

    # 添加锥形影响区域
    coi = time[-1] * np.sqrt(2)  # 锥形区域边界
    coi_years = 1/coi  # 转换为年份单位（假设freq=1/周期）
    ax2[ri, ci].fill(np.concatenate([t, t[-1:] + 1, t[-1:] + 1, t[:1] - 1, t[:1] - 1]),
               np.concatenate([coi_years, [1e-9], 1 / freq[-1:], 1 / freq[-1:], [1e-9]]),
               'k', alpha=0.3, hatch='x')#.fill_between(t, coi_years, 1/freq.max(), color='white', alpha=0.6, hatch='x', edgecolor='k')#

    #ax2[ri, ci].set_yscale('log')
    #ax2[ri, ci].set_ylim([np.min(1 / freq), np.max(1 / freq)])
    ax2[ri, ci].set_xlim([t.min(), t.max()])
    ax2[ri,ci].set_ylabel('Period')
    #ax2[ri,ci].set_yticks(np.arange(10, np.max(1 / freq), 10))
    #ax2[ri, ci].set_yticklabels([i for i in range(10, np.max(1 / freq),10)])
    ax2[ri, ci].set_xticks([0,9,19,29,39,49,59])
    ax2[ri, ci].set_xticklabels([1960,1970,1980,1990,2000,2010,2019])
    ax2[ri, ci].tick_params(axis='both', labelsize=8)
    ax2[ri, ci].set_title(t_l[indm], loc='left')
    #if ri == 2:
    ax2[ri, ci].set_xlabel('Year')
    # 4. 移除白边
    #ax2[ri, ci].set_position([0, 0, 1, 1])  # [left, bottom, width, height]
    # 2. 关闭自动缩放
    #ax2[ri, ci].set_autoscale_on(False)
    #if coli == 0:
        #ax_[ri, coli].set_ylabel('周期/年', fontsize=8)

ax21 = fig2.add_axes([0.92,0.15,0.01,0.68])
cb1 = plt.colorbar(im, cax=ax21, orientation='vertical')
cb1.ax.tick_params(labelsize=8)
#fig2.savefig('超前一月大西洋多年代际振荡指数-径流.jpg', dpi=300)
plt.show()
#
#     ax1[ri,ci].plot(yr_l, filter_run1['流量'], color='k')
#     yr_2d, run_2d = np.array(yr_l).reshape(-1,1), np.array(filter_run1['流量'])
#     s_, l_ = StandardScaler(), LinearRegression()
#     run_scaled = s_.fit_transform(run_2d.reshape(-1,1)).flatten()
#     l_.fit(yr_2d, run_scaled)
#     inter, slope = l_.intercept_, l_.coef_[0]
#     run1 = l_.predict(yr_2d)
#     run2 = s_.inverse_transform(run1.reshape(-1,1)).flatten()
#     ax1[ri,ci].plot(yr_l, run2, color='red')
#     slope1, intercept1, r_value1, p_value1, std_err1 = linregress(yr_2d.flatten(), run_scaled)
#     if p_value1 <= 0.1:
#         equation_ = f'y = {slope: .2f}x+{inter: .2f} *\np_value = {p_value1: .2f}'
#     elif p_value1 > 0.1:
#         equation_ = f'y = {slope: .2f}x+{inter: .2f}\np_value = {p_value1: .2f}'
#     ax1[ri,ci].text(0.97, 0.97, equation_, ha='right', va='top', transform=ax1[ri,ci].transAxes, fontsize=12, color='black', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
#     st_yrl = [_ for _ in range(1960,2020,10)]
#     for start_yri in st_yrl:
#         yri = [_ for _ in range(start_yri, start_yri+10)]
#         filter_run1i = grouped_run[grouped_run['year'].isin(yri)]
#         run_meani = np.mean(filter_run1i['流量'])
#         ax1[ri,ci].hlines(run_meani, start_yri, start_yri+9, colors='blue')
#     ax1[ri,ci].set_xlabel('年份', fontsize=12)
#     ax1[ri,ci].set_ylabel('径流量/($m^3/s$)', fontsize=12)
#     ax1[ri,ci].set_xticks([1960,1970,1980,1990,2000,2010,2019])
#     ax1[ri,ci].set_title(t_l[indm], loc='left', fontsize=12)
#plt.savefig(r'D:\25_研究生文件\陈-毕设图片\月径流年尺度时间序列.jpg', dpi=300)
#plt.show()

# def calculate_voronoi_weights(boundary_shp, stations_csv, output_csv):
#     """
#     计算站点泰森多边形面积权重并保存到原CSV
#
#     参数:
#         boundary_shp : str - 流域边界SHP文件路径
#         stations_csv : str - 站点CSV文件路径（需含经度Lon、纬度Lat）
#         output_csv : str - 输出CSV文件路径
#     """
#     # 1. 加载数据
#     basin = gpd.read_file(boundary_shp).dissolve()
#     stations = pd.read_csv(stations_csv)
#
#     # 2. 生成泰森多边形
#     coords = np.array(stations[['Lon', 'Lat']])
#     vor = Voronoi(coords)
#
#     # 3. 创建泰森多边形GeoDataFrame
#     polygons = []
#     for region in vor.regions:
#         if not region or -1 in region:  # 跳过空区域和无限区域
#             continue
#         polygons.append(Polygon(vor.vertices[region]))
#
#     gdf_voronoi = gpd.GeoDataFrame(geometry=polygons, crs=4326).to_crs(basin.crs)
#
#     # 4. 裁剪到流域边界并计算权重
#     gdf_voronoi = gpd.clip(gdf_voronoi, basin)
#     gdf_voronoi['area'] = gdf_voronoi.geometry.area
#     gdf_voronoi['weight'] = gdf_voronoi['area'] / gdf_voronoi['area'].sum()
#
#     # 5. 将权重关联回原CSV
#     stations['weight'] = gdf_voronoi['weight'].values
#
#     # 6. 保存结果
#     stations.to_csv(output_csv, index=False)

# pre_dir = r'D:\25_研究生文件\陈-毕设图片\Ytzup_tem'
# ytz_shp = gpd.read_file(r'D:\FD\data_\Ytz_upper\ytz_upper.shp')
# ytz_shp.to_crs('EPSG:4326')
# ytz_sta = pd.read_csv(r'D:\25_研究生文件\陈-毕设图片\Ytzup_sta_0514.csv', index_col=0)
# file_li = os.listdir(pre_dir)
# # def find_csv_by_station_id(station_id):
# #     # 创建站点序号到文件名的映射字典
# #     station_map = {
# #         1: "station_001.csv",
# #         2: "station_002.csv",
# #         3: "station_003.csv",
# #         # 添加更多映射...
# #         100: "station_100.csv"
# #     }
# #
# #     # 查找对应的文件名
# #     filename = station_map.get(station_id)
# station_map = {}
# for stai in ytz_sta['sta']:
#     station_map[stai] = '%d.csv'%(stai)
# dates = pd.date_range(start=f'1960-04-01', end=f'2019-06-30', freq='D')
# needi_dates = [di for di in dates if di.month in [4,5,6]]
# pre_df = pd.DataFrame(index=needi_dates, columns=file_li)
# for inds, fi in enumerate(file_li):
#     #filename = station_map.get(stai)
#     sta_pre = pd.read_csv(os.path.join(pre_dir, fi),header=None)
#     sta_pre1 = sta_pre[7].apply(lambda x: 0 if 10000 < x < 99999 and str(x).startswith('3') else x)
#     sta_pre2 = sta_pre1.apply(lambda x: 0 if x == -999 else x)
#     yri, mni, di = sta_pre[4], sta_pre[5], sta_pre[6]
#     df_datei = pd.DataFrame({'year':yri, 'month':mni, 'day':di})
#     datei = pd.to_datetime(df_datei)
#     data = pd.Series(index=datei, data=sta_pre2.values/10, name=fi)
#     pre_df[fi] = data
#
# def weighted_mean_skipna(data, weights, result_column='weighted_mean'):
#     """
#     计算加权平均值，自动跳过NaN值
#
#     参数:
#         data: DataFrame，每列是一个站点的数据
#         weights: Series或数组，各站点的面积权重（需与data列名匹配）
#
#     返回:
#         Series: 加权平均结果
#     """
#     # 确保权重是Series且索引与data列名对齐
#     if not isinstance(weights, pd.Series):
#         weights = pd.Series(weights, index=data.columns)
#
#     # 转换为numpy数组提高计算效率
#     data_arr = data.values
#     weights_arr = weights.values
#
#     # 计算有效权重和（跳过NaN）
#     valid_weights = np.where(np.isnan(data_arr), 0, weights_arr)
#     sum_weights = np.sum(valid_weights, axis=1)
#
#     # 计算加权和（跳过NaN）
#     weighted_sum = np.nansum(data_arr * weights_arr, axis=1)
#
#     # 计算加权平均
#     result = weighted_sum / sum_weights
#
#     # 处理全NaN行（避免除以0）
#     result[sum_weights == 0] = np.nan
#     # 将结果添加到原始DataFrame中
#     result_df = data.copy()
#     result_df[result_column] = result
#     return result_df#pd.Series(result, index=data.index, name='weighted_mean')
#
# # result_pre = weighted_mean_skipna(pre_df, ytz_sta['weight'], 'weighted_mean')
# # result_pre['yr'] = result_pre.index.year
# # result_pre['mn'] = result_pre.index.month
#
# pre_df['yr'] = pre_df.index.year
# pre_df['mn'] = pre_df.index.month
# pre_df['mean'] = pre_df.mean(axis=1)
# for indm,mni in enumerate(mnl):
#     if indm == 0:
#         filter_run = runoff[runoff['mnth'].isin(mni)]
#         pre1 = pre_df[pre_df['mn'].isin(mni)]
#     else:
#         filter_run = runoff[runoff['mnth'].isin([mni])]
#         pre1 = pre_df[pre_df['mn'].isin([mni])]
#     grouped_run = filter_run.groupby('year').mean().reset_index()
#     yr_l = [_ for _ in range(1960,2020)]
#     filter_run1 = grouped_run[grouped_run['year'].isin(yr_l)]
#     ri, ci = indm // 2, indm % 2
#
#     grouped_pre = pre1.groupby('yr').mean().reset_index()
#     #print(grouped_pre['weighted_mean'], filter_run1['流量'])
#     data = pd.DataFrame({
#         'Precipitation': grouped_pre['mean'].values,  # 降水量(mm)
#         'Runoff': filter_run1['流量'].values  # 径流量(m³/s)
#     })
#     #print(data)
#     # 方法一：使用Seaborn（快速绘图）
#     sns.regplot(
#         x=data['Precipitation'].values,
#         y=data['Runoff'].values,
#         data=data,
#         scatter_kws={'s': 10, 'alpha': 0.7, 'color': '#ff724c'},
#         line_kws={'color': '#fe420f', 'linewidth': 2},
#         ci=True, ax=ax1[ri,ci], label=''
#     )#ci=True  不显示置信区间
#     # 线性回归
#     slope, intercept, r_value, p_value, std_err = linregress(
#         data['Precipitation'],
#         data['Runoff']
#     )
#     r_squared = r_value ** 2
#     regression_eq = f'y = {slope:.2f}x + {intercept:.2f}'
#     text = f'''
#     {regression_eq}
#     p_value = {p_value:.4f}
#     '''
#     plt.gca().text(
#         x=0.62, y=0.86,
#         s=text,
#         transform=ax1[ri,ci].transAxes,
#         bbox=dict(facecolor='none', alpha=0.8, edgecolor='none')
#     )#R² = {r_squared:.3f}
#
#     # ----------------------
#     # 5. 图表美化
#     # ----------------------
#     if indm == 2 or indm == 3:
#         ax1[ri,ci].set_xlabel('温度/($\degree$C)', fontsize=12, labelpad=10)
#     if indm == 0 or indm == 2:
#         ax1[ri,ci].set_ylabel('径流量/($m^3/s$)', fontsize=12, labelpad=10)
#     ax1[ri, ci].set_title(t_l[indm], loc='left', fontsize=12)
# plt.savefig(r'D:\25_研究生文件\陈-毕设图片\温度-径流相关.jpg', dpi=300)
# plt.show()
# sta_lon, sta_lat = ytz_sta['lon_T'], ytz_sta['lat_T']
# #sta_geo = [Point(x,y) for x, y in zip(sta_lon, sta_lat)]
# coords = np.array(ytz_sta[['lon_T', 'lat_T']])
# vor = Voronoi(coords)
# # 3. 创建泰森多边形GeoDataFrame
# polygons = []
# for region in vor.regions:
#     if not region or -1 in region:  # 跳过空区域和无限区域
#         continue
#     polygons.append(Polygon(vor.vertices[region]))
#
# gdf_voronoi = gpd.GeoDataFrame(geometry=polygons, crs=4326).to_crs(ytz_shp.crs)
# # 4. 裁剪到流域边界并计算权重
# gdf_voronoi = gpd.clip(gdf_voronoi, ytz_shp)
# gdf_voronoi['area'] = gdf_voronoi.geometry.area
# gdf_voronoi['weight'] = gdf_voronoi['area'] / gdf_voronoi['area'].sum()
#
# # 5. 将权重关联回原CSV
# # # 只保留能生成有效多边形的站点
# # valid_indices = [i for i,region in enumerate(vor.regions)
# #                 if region and -1 not in region and i < len(gdf_voronoi)]
# # ytz_sta = ytz_sta.iloc[valid_indices].copy()
# # ytz_sta['weight'] = gdf_voronoi['weight'].values
# # 将站点转为GeoDataFrame
# gdf_stations = gpd.GeoDataFrame(
#     ytz_sta,
#     geometry=gpd.points_from_xy(ytz_sta.lon_T, ytz_sta.lat_T),
#     crs=gdf_voronoi.crs
# )
#
# # 空间连接获取权重
# merged = gpd.sjoin(gdf_stations, gdf_voronoi[['weight', 'geometry']], how='left')
# ytz_sta['weight'] = merged['weight']
# ytz_sta.to_csv(r'D:\25_研究生文件\陈-毕设图片\Ytzup_sta_0513.csv')
# print(ytz_sta)