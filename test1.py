import numpy as np
import pandas as pd
from geopy.distance import geodesic
from metpy.units import units  # 里面是单位
import metpy.constants  # 里面是常数
import metpy.calc  # 里面有各种计算函数

station = pd.read_excel('data/南方地区.xls')
sta = station['station'].values
print(sta)

def find_max_position(arr):
    max_value = arr[0]
    max_position = 0

    for i in range(1, len(arr)):
        if arr[i] > max_value:
            max_value = arr[i]
            max_position = i

    return max_position


def persistent_rainstorm_index1(pre_baoyu, i, j):
    """
    1.研究区域内日降水量大于等于区域降水阈值Rs（30mm）的相邻站点（距离≤350km）数≥4个站点。
	2.根据研究区域内日降水量大于区域强降水阈值Rs（30mm）的相邻站点中的最大、最小的经纬度绘制矩形，
	矩形中心到四条边的距离扩大一倍的大矩形范围内的平均日降水量超过阈值Rt（研究区域雨季气候平均日降水量加上半个标准差）。
    :param pre_baoyu:降水数据数组，横轴时间，纵轴站点，当降水大于等于30为1，反之为0
    :param i: 第i年
    :param j: 第j天
    :return: 返回前两个条件是否满足，满足返回1，不满足返回0
    """
    sta_baoyu = sta[np.where(pre_baoyu[i * days + j])] # 找到暴雨站点
    sta_valid_distance = np.zeros((len(sta_baoyu), len(sta_baoyu))) # 创建统计暴雨站点距离是否满足的数组
    # 计算暴雨站点距离
    for m in range(len(sta_baoyu)):
        for h in range(len(sta_baoyu)):
            lon1, lat1 = station[station['station'] == sta_baoyu[m]]['lon'].values, \
                         station[station['station'] == sta_baoyu[m]]['lat'].values
            lon2, lat2 = station[station['station'] == sta_baoyu[h]]['lon'].values, \
                         station[station['station'] == sta_baoyu[h]]['lat'].values
            distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
            # print(lon1)
            # 当距离满足时数组值为1
            if distance <= 350:
                sta_valid_distance[m, h] = 1
    try:
        # 判断相邻站点（距离≤350km）数≥4个站点
        if np.max(np.sum(sta_valid_distance, axis=0)) >= len(sta) * 4 * 0.01:
            # print(sta_baoyu[sta_valid_distance[find_max_position(np.sum(sta_valid_distance, axis=0))] == 1])
            sta_day_baoyu = sta_baoyu[sta_valid_distance[find_max_position(np.sum(sta_valid_distance, axis=0))] == 1]
            sta_day_baoyu_data = station[station['station'].isin(sta_day_baoyu)]
            lon_min, lon_max = np.min(sta_day_baoyu_data['lon'].values), np.max(sta_day_baoyu_data['lon'].values)
            lat_min, lat_max = np.min(sta_day_baoyu_data['lat'].values), np.max(sta_day_baoyu_data['lat'].values)
            lon_2max = (lon_max + lon_min) / 2 + (lon_max - lon_min)
            lon_2min = (lon_max + lon_min) / 2 - (lon_max - lon_min)
            lat_2max = (lat_max + lat_min) / 2 + (lat_max - lat_min)
            lat_2min = (lat_max + lat_min) / 2 - (lat_max - lat_min)
            sta_quyu = station[
                (station['lon'] <= lon_2max) & (station['lon'] >= lon_2min) & (station['lat'] <= lat_2max) & (
                        station['lat'] >= lat_2min)]['station'].values
            sta_quyu = [str(num) for num in sta_quyu]
            # print(sta_quyu)
            print(pre[sta_quyu].iloc[i * days + j].values)
            # 矩形中心到四条边的距离扩大一倍的大矩形范围内的平均日降水量超过阈值Rt
            if np.nanmean(pre[sta_quyu].iloc[i * days + j].values) >= yuzhi: # 研究区域雨季气候平均日降水量加上半个标准差
                return 1, 1
            else:
                return 1, 0
        else:
            return 0, 0
    except ValueError as e:
        return 0, 0


def persistent_rainstorm_index3(pre_day, pre_baoyu, i, j):
    """
    3.（3）研究区域内日降水量大于区域强降水阈值Rs的站点至少有一站与前一天日降水量大于Rs的站点距离≤200km或区域内较大雨区
    （超过雨季气候平均值加1倍标准差）与前一天的较大雨区重合率大于20%。
    :param pre_day:
    :param pre_baoyu:
    :param i:
    :param j:
    :return:满足第三个条件返回1，否则返回0
    """
    if i * days + j < days * (i + 1) - 1:
        sta_baoyu = sta[np.where(pre_baoyu[i * days + j])]
        sta_baoyu_t = sta[np.where(pre_baoyu[i * days + j + 1])]
        n1 = sta[np.where(pre_day >= yuzhi_1)]
        n2 = sta[np.where(pre_arr[i * days + j + 1, :] >= yuzhi_1)]
        # 原方案
        # if (len(sta_baoyu) != 0) & (len(sta_baoyu_t) != 0):
        #     common_elements = np.intersect1d(sta_baoyu, sta_baoyu_t)
        #     # print(common_elements, sta_baoyu, sta_baoyu_t)
        #     # print(common_elements)
        #     if common_elements >= 1:
        #         return 1
        #     else:
        #         return 0
        # 8.10改方案
        if (len(sta_baoyu) != 0) & (len(sta_baoyu_t) != 0):
            sta_valid_distance_1 = np.zeros((len(sta_baoyu), len(sta_baoyu_t)))
            for m in range(len(sta_baoyu)):
                for h in range(len(sta_baoyu_t)):
                    lon1, lat1 = station[station['station'] == sta_baoyu[m]]['lon'].values, \
                                 station[station['station'] == sta_baoyu[m]]['lat'].values
                    lon2, lat2 = station[station['station'] == sta_baoyu_t[h]]['lon'].values, \
                                 station[station['station'] == sta_baoyu_t[h]]['lat'].values  # !!!!
                    distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
                    # print(lon1)
                    if distance <= 200:
                        sta_valid_distance_1[m, h] = 1
            if np.sum(sta_valid_distance_1) >= 1:
                return 1
            else:
                return 0
        elif (len(n1) != 0) & (len(n2) != 0):
            common_elements_1 = np.intersect1d(n1, n2)
            # print(len(common_elements_1), len(n1), len(n2), np.min([len(n1), len(n2)]))
            if len(common_elements_1) / np.min([len(n1), len(n2)]) >= 0.2:
                return 1
            else:
                return 0
        else:
            return 0
    else:
        return 0

days = 183
pre_baoyu = np.zeros((days * 63, len(sta))) # 判断是否暴雨数组
pre = pd.read_csv('data/南方地区4-9月降水合并(1960-2022).csv', na_values=[np.nan])
print(np.where(np.isnan(pre.iloc[:, 1:].values)))
pre_arr = pre.iloc[:, 1:].values  # 提取后的时间×站点的数组，降水数组
pre_arr[np.where(np.isnan(pre.iloc[:, 1:].values))] = 0
print(np.where(np.isnan(pre_arr)))

pre_mean = np.nanmean(pre.iloc[:, 1:].values, axis=1)
print(pre_mean)
# pre_ji_mean = pre_mean.reshape((60, 92)).mean(1)
yuzhi = np.nanmean(pre_mean) + 0.5 * np.nanstd(pre_mean)
yuzhi_1 = np.nanmean(pre_mean) + np.nanstd(pre_mean)
print(np.nanmean(pre_mean), np.nanstd(pre_mean), yuzhi, yuzhi_1)

Rs = 30 # 设定暴雨阈值
pre_baoyu[pre_arr >= Rs] = 1   # !!!!
# 统计三个条件是否满足，index1_gather，index2_gather，index3_gather
index1_gather = np.zeros(days * 63)
index2_gather = np.zeros(days * 63)
index3_gather = np.zeros(days * 63)

for i in np.arange(63):
    for j in np.arange(days):
        pre_day = pre_arr[i * days + j, :]
        index1, index2 = persistent_rainstorm_index1(pre_baoyu, i, j)
        index3 = persistent_rainstorm_index3(pre_day, pre_baoyu, i, j)

        index1_gather[i * days + j] = index1
        index2_gather[i * days + j] = index2
        if i * days + j < (i + 1) * days - 1:
            index3_gather[i * days + j + 1] = index3
        print(index1, index2, index3)
# 统计三个指标，以备后续事件判断
df = pd.DataFrame()
df['index1'] = index1_gather
df['index2'] = index2_gather
df['index3'] = index3_gather
df.to_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv', index=False)

# 增加一列index_day，判断区域强降水日或是区域强降水持续日
data = pd.read_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv')
index1 = data['index1'].values
index2 = data['index2'].values
index3 = data['index3'].values
index_day = np.zeros(days * 63)
# 若当日满足以上（1）、（2）两个条件则确定为一个区域强降水日。
for i in range(days * 63):
    if (index1[i] == 1) & (index2[i] == 1):
        index_day[i] = 1
# 若当日同时满足以上（1）、（2）、（3）三个条件，并且前一日满足以上（1）、（2）两个条件，则把当日确定为一个区域强降水持续日。
for i in range(days * 63):
    if (i > 0) & (index1[i] == 1) & (index2[i] == 1) & (index3[i] == 1) & (index1[i - 1] == 1) & (index2[i - 1] == 1):
        index_day[i] = 2
data['index_day'] = index_day
print(data)
data.to_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv', index=False)

# 选出区域持续性强降水过程
pre_iii = pd.read_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv')
data = pre_iii['index_day'].values
# 存储区域强降水过程的起始索引和持续天数
processes = []

i = 0
while i < len(data):
    if data[i] == 1:  # 遇到强降水日
        start_index = i
        duration = 1

        # 查找强降水日后的连续强降水持续日
        j = i + 1
        while j < len(data) and data[j] == 2:
            duration += 1
            j += 1

        # 如果连续强降水持续日大于等于2天，添加为区域持续性强降水过程
        if duration >= 3:
            processes.append((start_index, duration))

        # 更新循环索引
        i = j
    else:
        i += 1

# 输出区域持续性强降水过程
# date_range = pd.date_range(start='1960-01-01', end='2019-12-31', freq='D')
# 打开文件
file = open("output(30).txt", "w+")
Rs = 30
baoyu_start = []
baoyu_end = []
baoyu_day1_sta = []
baoyu_pre = []
baoyu_pre_stre = []
baoyu_day = []
baoyu_area = []
xuhao = []
baoyu_time = []
baoyu_day_sta = []
baoyu_day_pre = []
sta_num = []
baoyu_range = []
baoyu_xxxx = []
xxx = 0
for process in range(len(processes)):
    start_index, duration = processes[process]
    # print(pre['datetime'][start_index], pre['datetime'][start_index + duration - 1],
    #       sta[np.where(pre_arr[start_index] >= Rs)])
    # print(f"区域持续性强降水过程起始索引：{start_index}，持续天数：{duration}")
    # baoyu_start.append(pre['datetime'][start_index])
    # baoyu_end.append(pre['datetime'][start_index + duration - 1])
    # baoyu_day1_sta.append(list(sta[np.where(pre_arr[start_index] >= Rs)]))
    sta_baoyu_sj = []
    sta_baoyu_sj_1 = []
    for i in range(duration):
        # sta_baoyu_jh = sta_baoyu_jh + list(sta[np.where(pre_arr[start_index + i] >= Rs)])
        # print(list(sta[np.where(pre_arr[start_index + i] >= Rs)]))
        sta_baoyu_jh = list(sta[np.where(pre_arr[start_index + i] >= Rs)])
        # sta_baoyu_jh_1 = list(sta[np.where(pre_arr[start_index + i] >= 50)])
        print(f'第{i + 1}日站点', sta_baoyu_jh, file=file)
        # print(sta_baoyu_jh_1)
        sta_baoyu_jh = [str(num) for num in sta_baoyu_jh]
        # sta_baoyu_jh_1 = [str(num) for num in sta_baoyu_jh_1]
        # print(pre[sta_baoyu_jh])
        print(f'第{i + 1}日降水', pre[sta_baoyu_jh].iloc[start_index + i].values, file=file)
        print(f'第{i + 1}日降水平均', np.nanmean(pre[sta_baoyu_jh].iloc[start_index + i].values), file=file)
        # print(np.nanmean(pre[sta_baoyu_jh_1].iloc[start_index + i].values))
        # print(np.nanmean(pre[sta_baoyu_jh].iloc[start_index + i].values))
        sta_baoyu_sj.append(np.nanmean(pre[sta_baoyu_jh].iloc[start_index + i].values))
        # sta_baoyu_sj_1.append(np.nanmean(pre[sta_baoyu_jh_1].iloc[start_index + i].values))
    print(pre['datetime'][start_index], '事件逐日降水', sta_baoyu_sj, '平均降水', np.mean(sta_baoyu_sj), file=file)
    print('-------------------------------', file=file)
    # print(pre['datetime'][start_index], sta_baoyu_sj_1)
    if np.mean(sta_baoyu_sj) >= 50:
        sta_baoyu_sj_2 = []
        xxx += 1

        #  完整事件输出
        for j in range(duration):
            sta_baoyu_jh_2 = list(sta[np.where(pre_arr[start_index + j] >= Rs)])
            sta_baoyu_jh_3 = [str(num) for num in sta_baoyu_jh_2]
            xuhao.append(xxx)
            baoyu_time.append(pre['datetime'][start_index + j])
            baoyu_xxxx.append(start_index + j)
            baoyu_day_sta.append(sta_baoyu_jh_2)
            sta_num.append(len(sta_baoyu_jh_2))
            if len(sta_baoyu_jh_2) > 10:
                baoyu_range.append('大范围')
            else:
                baoyu_range.append('小范围')
            baoyu_day_pre.append(np.nanmean(pre[sta_baoyu_jh_3].iloc[start_index + j].values))
            baoyu_area.append(np.sum(station[station['station'].isin(sta_baoyu_jh_2)]['权重'].values) * nanfang_area)
            print(sta_baoyu_jh_2)

file.close()

df_day = pd.DataFrame()
df_day['xuhao'] = xuhao
df_day['baoyu_time'] = baoyu_time
df_day['baoyu_xxxx'] = baoyu_xxxx

df_day['baoyu_day_sta'] = baoyu_day_sta
df_day['sta_num'] = sta_num
df_day['baoyu_day_pre'] = baoyu_day_pre
df_day['baoyu_area'] = baoyu_area
df_day['baoyu_range'] = baoyu_range
df_day.to_csv('data/4-9月持续性暴雨统计(9.13 Rs=30 1960-2022).csv', index=False)


data = pd.read_csv('data/4-9月持续性暴雨统计(9.13 Rs=30 1960-2022).csv')
nanfang_area = (17.98 + 23.76 + 3.54 + 39.41 + 17.6167) * 10000  #  南方地区面积平方千米
# xuhao = data['xuhao'].values
xuhao_final = data['xuhao'].values[-1]

baoyu_pre = []
baoyu_start = []
baoyu_xxxx = []
baoyu_pre_stre = []
baoyu_day = []
baoyu_area = []
baoyu_sta = []
baoyu_sta_num = []
baoyu_max_pre = []
xuhao = []
for i in np.arange(1, xuhao_final + 1):
    event = data[data['xuhao'] == i]
    # print(data[data['xuhao'] == i])
    xuhao.append(i)
    baoyu_pre.append(np.sum(event['baoyu_day_pre'].values))
    baoyu_pre_stre.append(np.sum(event['baoyu_day_pre'].values) / len(event['baoyu_day_pre'].values))
    baoyu_day.append(len(event['baoyu_day_pre'].values))
    baoyu_start.append(event['baoyu_time'].values[0])
    baoyu_xxxx.append(event['baoyu_xxxx'].values[0])
    baoyu_day_sta = []
    for j in range(len(event['baoyu_day_pre'].values)):
        # print(len(event['baoyu_day_sta'].values[0]))
        baoyu_day_sta = baoyu_day_sta + ast.literal_eval(event['baoyu_day_sta'].values[j])
        print(baoyu_day_sta)
    print(list(set(baoyu_day_sta)))
    baoyu_day_sta = list(set(baoyu_day_sta))
    print(np.sum(station[station['station'].isin(baoyu_day_sta)]['权重'].values) * nanfang_area)
    baoyu_area.append(np.sum(station[station['station'].isin(baoyu_day_sta)]['权重'].values) * nanfang_area)
    baoyu_sta.append(baoyu_day_sta)
    baoyu_sta_num.append(len(baoyu_day_sta))
    baoyu_max_pre.append(np.max(event['baoyu_day_pre'].values))

df_day = pd.DataFrame()
df_day['xuhao'] = xuhao
df_day['baoyu_start'] = baoyu_start
df_day['baoyu_xxxx'] = baoyu_xxxx
df_day['baoyu_pre'] = baoyu_pre
df_day['baoyu_pre_stre'] = baoyu_pre_stre
df_day['baoyu_day'] = baoyu_day
df_day['baoyu_area'] = baoyu_area
df_day['baoyu_sta'] = baoyu_sta
df_day['baoyu_sta_num'] = baoyu_sta_num
df_day['baoyu_max_pre'] = baoyu_max_pre
df_day.to_csv('data/4-9月持续性暴雨事件(9.20 1960-2022).csv', index=False)


data = pd.read_csv('data/4-9月持续性暴雨事件(9.20 1960-2022).csv')
data.set_index('baoyu_start', inplace=True)
data.index = pd.to_datetime(data.index)
# print(data)
data1 = pd.read_csv('data/4-9月持续性暴雨统计(9.13 Rs=30 1960-2022).csv')
data1.set_index('baoyu_time', inplace=True)
data1.index = pd.to_datetime(data1.index)

baoyu_year_str = []
baoyu_year_day = []
baoyu_year_aff_day = []
baoyu_year_area = []
baoyu_sjdj_area = []
baoyu_sjdj_area_mean = []
baoyu_year_acc_times = []
baoyu_year_acc_time = []
for i in range(63):
    data_year = data[(data.index.year == 1960 + i) & (data.index.month.isin([4, 5, 6, 7, 8, 9]))]
    print(data_year)
    pre = np.sum(data_year['baoyu_pre'].values)
    pre_str = np.mean(data_year['baoyu_pre_stre'].values)
    pre_day = np.mean(data_year['baoyu_day'].values)
    baoyu_year_str.append(pre_str)
    baoyu_year_day.append(pre_day)
    baoyu_year_aff_day.append(np.sum(data_year['baoyu_day'].values * data_year['baoyu_area'].values))
    baoyu_day_sta = []
    for j in range(len(data_year['baoyu_sta'].values)):
        # print(len(event['baoyu_day_sta'].values[0]))
        baoyu_day_sta = baoyu_day_sta + ast.literal_eval(data_year['baoyu_sta'].values[j])
        print(baoyu_day_sta)
    print(list(set(baoyu_day_sta)))
    baoyu_day_sta = list(set(baoyu_day_sta))
    baoyu_year_area.append(np.sum(station[station['station'].isin(baoyu_day_sta)]['权重'].values) * nanfang_area)
    baoyu_sjdj_area.append(np.sum(data_year['baoyu_area'].values))
    baoyu_sjdj_area_mean.append(np.mean(data_year['baoyu_area'].values))
    baoyu_year_acc_times.append(len(data_year['baoyu_area'].values))
    baoyu_year_acc_time.append(np.sum(data_year['baoyu_day'].values))

baoyu_year_acc_pre = []
baoyu_year_acc_area = []
baoyu_year_acc_pre_1 = []
baoyu__year_acc_time_1 = []
for j in range(63):
    data1_year = data1[(data1.index.year == 1960 + j) & (data1.index.month.isin([4, 5, 6, 7, 8, 9]))]
    pre_area = data1_year['baoyu_area'].values
    pre_str = data1_year['baoyu_day_pre'].values
    pre_day_area = np.sum(data1_year['baoyu_area'])
    baoyu_year_acc_pre.append(np.sum(pre_area * 100000 * pre_str * 0.001))
    baoyu_year_acc_area.append(pre_day_area)
    baoyu_year_acc_pre_1.append(np.sum(data1_year['baoyu_day_pre'].values))
    baoyu__year_acc_time_1.append(len(data1_year['baoyu_day_pre'].values))

df = pd.DataFrame()
# df = pd.read_csv('data/4-9月持续性暴雨事件年际变化(8.20).csv')
df['日均强度'] = baoyu_year_str
df['累计降水（立方米）'] = baoyu_year_acc_pre  # 单位立方米
df['持续日数'] = baoyu_year_day
df['影响日数'] = baoyu_year_aff_day
df['范围（平方千米）'] = baoyu_year_acc_area
df['范围（去重后平方千米）'] = baoyu_year_area
df['范围（事件内去重各事件不去重 平方千米）'] = baoyu_sjdj_area
df['pj范围（事件内去重各事件不去重 平方千米）'] = baoyu_sjdj_area_mean
df['持续性暴雨事件频次'] = baoyu_year_acc_times
df['总雨日数'] = baoyu_year_acc_time
df['总雨日数(4-9月内)'] = baoyu__year_acc_time_1
df['累计降水量'] = baoyu_year_acc_pre_1
df.to_csv('data/4-9月持续性暴雨事件年际变化(9.23 1960-2022).csv', index=False)