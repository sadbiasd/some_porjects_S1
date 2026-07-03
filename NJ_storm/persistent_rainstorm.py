# -*- coding：utf-8 -*-
import os
import numpy as np
import pandas as pd
import datetime
from geopy.distance import geodesic
from itertools import product
import re



pre_dir = r'D:\pythonProject5\NJ_Storm\5_station'
Rs,Rt1,Rt2 = 15,13.333,21.7346
df235 = pd.read_csv(os.path.join(pre_dir,'58235.csv'),header=0,index_col=None)
df235 = df235[pd.to_datetime(df235['datetime']).dt.month.isin([5,6,7,8])]
df235_1 = df235[df235['pre'] >= Rs]
#df235_1.to_csv(r'D:\pythonProject5\NJ_Storm\535_1.csv')
df237 = pd.read_csv(os.path.join(pre_dir,'58237.csv'),header=0,index_col=None)
df237 = df237[pd.to_datetime(df237['datetime']).dt.month.isin([5,6,7,8])]
df237_1 = df237[df237['pre'] >= Rs]
df238 = pd.read_csv(os.path.join(pre_dir,'58238.csv'),header=0,index_col=None)
df238 = df238[pd.to_datetime(df238['datetime']).dt.month.isin([5,6,7,8])]
df238_1 = df238[df238['pre'] >= Rs]
df339 = pd.read_csv(os.path.join(pre_dir,'58339.csv'),header=0,index_col=None)
df339 = df339[pd.to_datetime(df339['datetime']).dt.month.isin([5,6,7,8])]
df339_1 = df339[df339['pre'] >= Rs]
df340 = pd.read_csv(os.path.join(pre_dir,'58340.csv'),header=0,index_col=None)
df340 = df340[pd.to_datetime(df340['datetime']).dt.month.isin([5,6,7,8])]
df340_1 = df340[df340['pre'] >= Rs]
#df340_1.to_csv(r'D:\pythonProject5\NJ_Storm\540_1.csv')

start_date ,end_date= datetime.date(1961,1,1), datetime.date(2020,12,31)#2020
date_range = pd.date_range(start=start_date,end=end_date,freq='D')
coord = pd.read_csv(r'D:\pythonProject5\NJ_Storm\sta_coords.csv',index_col=None,header=0)
station = pd.read_csv(r'D:\pythonProject5\NJ_Storm\sta_coords.csv',index_col=None,header=0)
sta = station['sta'].values
#print(coord)
#print(coord['sta'].values)
sta_ = ['58235','58237','58238','58339','58340']
sta_int = list(map(int,sta_))
df_ = [df235,df237,df238,df339,df340]
df_1 = [df235_1,df237_1,df238_1,df339_1,df340_1]
rs_d,prs_d,prs_p = pd.DataFrame(), pd.DataFrame(),pd.DataFrame()
prsp_dic = {}
for d_i,days in enumerate(date_range):
    #days_obj = datetime.datetime.strptime(days,"%Y-%m-%d %H:%M:%S")
    #print(days)
    sta_i = [sta_[st_i] for st_i,dfi in enumerate(df_1) if days.date() in [date2.date() for date2 in [datetime.datetime.strptime(date1,"%Y-%m-%d") for date1 in dfi['datetime'].values]]]#  dfi[dfi['datetime'] == days]['pre'].values >= Rs
    #print(sta_i)
    Rs_dic,Prs_dic = {},{}
    dis_l = []
    yesterday = days - datetime.timedelta(days=1)
    if len(sta_i) > 1:
        # _1 = [coord[coord['sta'] == st_i]['lat'].values for i1, st_i in enumerate(sta_i)]
        # _2 = [st_i for i1, st_i in enumerate(sta_i)]
        # print(_2)
        lat_min, lat_max = min([coord[coord['sta'] == int(st_i)]['lat'].values for i1,st_i in enumerate(sta_i)]), max([coord[coord['sta'] == int(st_i)]['lat'].values for i1,st_i in enumerate(sta_i)])
        lon_min, lon_max = min([coord[coord['sta'] == int(st_i)]['lon'].values for i1,st_i in enumerate(sta_i)]), max([coord[coord['sta'] == int(st_i)]['lon'].values for i1,st_i in enumerate(sta_i)])
        #print(lat_min,lat_max,lon_max,lon_min)
        lat_center, lon_center = (lat_max[0] + lat_min[0]) / 2, (lon_max[0] + lon_min[0]) / 2
        lat_bottom, lat_up = lat_center - (lat_max[0] - lat_min[0]) , lat_center + (lat_max[0] - lat_min[0])
        lon_left, lon_right = lon_center - (lon_max[0] - lon_min[0]) , lon_center + (lon_max[0] - lon_min[0])
        #print(lat_up,lat_bottom,lon_left,lon_right)
        filtered_st = coord[(coord['lat'] >= lat_bottom) & (coord['lat'] <= lat_up) & (coord['lon'] >= lon_left) & (coord['lon'] <= lon_right)]['sta'].values
        #print(filtered_st,sta_i)
        sta_sel1 = [_i for _i,sta in enumerate(sta_int) if sta in filtered_st]
        pre_i = [df_[_i][pd.to_datetime(df_[_i]['datetime']).dt.date == days.date()]['pre'].values for _i in sta_sel1]
        #pre_i = [df_[_i][date2.date() == days.date() for date2 in [datetime.datetime.strptime(date1,"%Y-%m-%d") for date1 in df_[_i]['datetime'].values]]['pre'].values for _i in sta_sel1]
        #print(pre_i)
        pre_i2 = np.mean(pre_i)
        sta_sel2 = [_i for _i, sta in enumerate(sta_int) if sta in list(map(int,sta_i))]
        pre_i1 = [df_[_i][pd.to_datetime(df_[_i]['datetime']).dt.date == days.date()]['pre'].values for _i in sta_sel2]
        pre_i3 = np.mean(pre_i1)
        #print(pre_i2)
        if pre_i2 >= Rt1:
            Rs_dic['datetime'] = days.date()
            Rs_dic['pre'] = pre_i1
            Rs_dic['sta'] = [sta_int[i_] for i_ in sta_sel2]
            Rs_dic['pre_mean'] = pre_i3
            df1 = pd.DataFrame(Rs_dic)
            rs_d = pd.concat([rs_d,df1])
            rs_d['datetime'] = pd.to_datetime(rs_d['datetime'])
            #print(rs_d)
            if yesterday.date() not in rs_d['datetime'].dt.date.tolist():#(yesterday.date() not in pd.to_datetime(rs_d['datetime'].dt.date.tolist()))
                #print(rs_d['datetime'].dt.date.values)
                continue
            else:
                #print(yesterday, rs_d['datetime'].values)
                yester_row = rs_d[rs_d['datetime'] == yesterday]
                to_row = rs_d[rs_d['datetime'] == days]
                yester_st1, to_st1 = [st_ for id_, st_ in enumerate(yester_row['sta'].values) if yester_row['pre'].values[id_] >= Rs], \
                                     [st_ for id_, st_ in enumerate(to_row['sta'].values) if to_row['pre'].values[id_] >= Rs]
                co_st1 = list(set(yester_st1) & set(to_st1))
                yester_lon,yester_lat = [coord[coord['sta'] == st_]['lon'].values for st_ in yester_st1], [coord[coord['sta'] == st_]['lat'].values for st_ in yester_st1]
                to_lon, to_lat = [coord[coord['sta'] == st_]['lon'].values for st_ in yester_st1], [coord[coord['sta'] == st_]['lat'].values for st_ in yester_st1]
                #print(yester_lon,to_lon)
                for coord1,coord2 in product(zip(yester_lat,yester_lon),zip(to_lat,to_lon)):
                    dis = geodesic(coord1,coord2).kilometers
                    dis_l.append(dis)
                #print(dis_l)
                yester_st2, to_st2 = [st_ for id_, st_ in enumerate(yester_row['sta'].values) if yester_row['pre'].values[id_] >= Rt2], \
                                     [st_ for id_, st_ in enumerate(to_row['sta'].values) if to_row['pre'].values[id_] >= Rt2]
                #print(co_st2)
                #print(Crb)
                if len(yester_st1) != 0 and len(to_st1) != 0:
                    if any(dis_i <= 200 for dis_i in dis_l):
                        Prs_dic['datetime'] = days
                        Prs_dic['pre'] = pre_i1
                        Prs_dic['sta'] = [sta_int[i_] for i_ in sta_sel2]
                        Prs_dic['pre_mean'] = pre_i3
                        if prs_d.empty or yesterday.date() not in prs_d['datetime'].dt.date.tolist():
                            # if not prs_d.empty:
                            #     print(yesterday,prs_d['datetime'].dt.date.tolist())
                            Prs_dic['length'], prsp_dic['length'] = 2, 2
                            prsp_dic['end_day'] = days
                            prsp_dic['sta'] = [yester_row['sta'].values] + [to_row['sta'].values]
                            prsp_dic['pre'] = [yester_row['pre'].values] + [to_row['pre'].values]
                            prsp_dic['pre_mean'] = [yester_row['pre_mean'].values] + [to_row['pre_mean'].values]
                        elif yesterday.date() in prs_d['datetime'].dt.date.tolist():
                            # print(yesterday, prs_d['datetime'].dt.date.tolist())
                            Prs_dic['length'] = prs_d[prs_d['datetime'] == yesterday]['length'].values[0] + 1
                            prsp_dic['length'] = prs_d[prs_d['datetime'] == yesterday]['length'].values[0] + 1
                            prsp_dic['end_day'] = days
                            prsp_dic['sta'] = prsp_dic['sta'] + [to_row['sta'].values]
                            prsp_dic['pre'] = prsp_dic['pre'] + [to_row['pre'].values]
                            prsp_dic['pre_mean'] = prsp_dic['pre_mean'] + [to_row['pre_mean'].values]
                            # print(prsp_dic)
                        df2 = pd.DataFrame(Prs_dic)
                        prs_d = pd.concat([prs_d, df2])
                        prs_d['datetime'] = pd.to_datetime(prs_d['datetime'])
                    else:
                        if prsp_dic:
                            if yesterday == prsp_dic['end_day']:
                                #print(days,yesterday,prsp_dic)
                                if prsp_dic['length'] >= 3:
                                    df3 = pd.json_normalize(prsp_dic)
                                    prs_p = pd.concat([prs_p, df3])
                                    # print(prs_p,prsp_dic)
                                prsp_dic.clear()
                elif len(yester_st2) != 0 and len(to_st2) != 0:
                    co_st2 = list(set(yester_st2) & set(to_st2))
                    Crb = len(co_st2) / min(len(yester_st2), len(to_st2))  #
                    if Crb >= 0.2:  #else即还只是个暴雨日
                        Prs_dic['datetime'] = days
                        Prs_dic['pre'] = pre_i1
                        Prs_dic['sta'] = [sta_int[i_] for i_ in sta_sel2]
                        Prs_dic['pre_mean'] = pre_i3
                        if prs_d.empty or yesterday.date() not in prs_d['datetime'].dt.date.tolist():
                            # if not prs_d.empty:
                            #     print(yesterday,prs_d['datetime'].dt.date.tolist())
                            Prs_dic['length'], prsp_dic['length'] = 2, 2
                            prsp_dic['end_day'] = days
                            prsp_dic['sta'] = [yester_row['sta'].values] + [to_row['sta'].values]
                            prsp_dic['pre'] = [yester_row['pre'].values] + [to_row['pre'].values]
                            prsp_dic['pre_mean'] = [yester_row['pre_mean'].values] + [to_row['pre_mean'].values]
                        elif yesterday.date() in prs_d['datetime'].dt.date.tolist():
                            #print(yesterday, prs_d['datetime'].dt.date.tolist())
                            Prs_dic['length'] = prs_d[prs_d['datetime'] == yesterday]['length'].values[0] + 1
                            prsp_dic['length'] = prs_d[prs_d['datetime'] == yesterday]['length'].values[0] + 1
                            prsp_dic['end_day'] = days
                            prsp_dic['sta'] = prsp_dic['sta'] + [to_row['sta'].values]
                            prsp_dic['pre'] = prsp_dic['pre'] + [to_row['pre'].values]
                            prsp_dic['pre_mean'] = prsp_dic['pre_mean'] + [to_row['pre_mean'].values]
                            #print(prsp_dic)
                        df2 = pd.DataFrame(Prs_dic)
                        prs_d = pd.concat([prs_d, df2])
                        prs_d['datetime'] = pd.to_datetime(prs_d['datetime'])
                    else :
                        if prsp_dic:
                            if yesterday == prsp_dic['end_day']:
                                #print(days,yesterday,prsp_dic)
                                if prsp_dic['length'] >= 3:
                                    df3 = pd.json_normalize(prsp_dic)
                                    prs_p = pd.concat([prs_p,df3])
                                    #print(prs_p,prsp_dic)
                                prsp_dic.clear()
                else:
                    if prsp_dic:
                        if yesterday == prsp_dic['end_day']:
                            # print(days,yesterday,prsp_dic)
                            if prsp_dic['length'] >= 3:
                                df3 = pd.json_normalize(prsp_dic)
                                prs_p = pd.concat([prs_p, df3])
                                # print(prs_p,prsp_dic)
                            prsp_dic.clear()
        else:
            if prsp_dic:
                if yesterday == prsp_dic['end_day']:
                    #print(days,yesterday,prsp_dic)
                    if prsp_dic['length'] >= 3:
                        df3 = pd.json_normalize(prsp_dic)
                        prs_p = pd.concat([prs_p, df3])
                prsp_dic.clear()
    else:
        if prsp_dic:
            if yesterday == prsp_dic['end_day']:
                #print(days,yesterday,prsp_dic)
                if prsp_dic['length'] >= 3:
                    df3 = pd.json_normalize(prsp_dic)
                    prs_p = pd.concat([prs_p, df3])
                    #print(prs_p)
            prsp_dic.clear()
print(prs_p)
prs_p.to_csv(r'D:\pythonProject5\NJ_Storm\pre25_15_5-8mnth.csv',index=False)


# for i2,prs_i in prs_d.iterrows():
#     if prs_i['length'] >= 3:
#         i3 = i2 + 1
#         if prs_d.loc[i3,'datetime'].values[0] == prs_i['datetime'].values[0] + datetime.timedelta(days = 1):
#             continue
#         else:
#             day_range = pd.date_range(start=prs_i['datetime'].values[0] - datetime.timedelta(days=prs_i['length'].values - 1), end=prs_i['datetime'].values[0])

    # if days not in df235['datetime'].values and days not in df237['datetime'].values and days not in df238['datetime'].values and days not in df339['datetime'].values and days not in df340['datetime'].values:
    #     continue
    # else:
    #     print()

#df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\prs_progress21_30_1-12mnth.csv',index_col=0,header=0)
# df1 = pd.DataFrame()
# #print(df['pre_mean'].values[0])
# for ind_, i in enumerate(prs_p['pre_mean'].values):
#     print(1)
#     i1 = re.findall(r"array\(\[([^\]]+)\]\)",i)
#     i2 = [list(map(float, i3.split(','))) for i3 in i1]
#     mea_ = np.mean([i3[0] for i3 in i2])
#     if mea_ >= 50:
#         row = prs_p.iloc[ind_]
#         df1 = pd.concat([df1, row.to_frame().T])
# df1.to_csv(r'D:\pythonProject5\NJ_Storm\pre_30_meanover50_5-8mnth.csv')

# def find_max_position(arr):
#     max_value = arr[0]
#     max_position = 0
#
#     for i in range(1, len(arr)):
#         if arr[i] > max_value:
#             max_value = arr[i]
#             max_position = i
#
#     return max_position
# def persistent_rainstorm_index1(pre_baoyu, i, j):
#     """
#     1.研究区域内日降水量大于等于区域降水阈值Rs（30mm）的相邻站点（距离≤350km）数≥4个站点。
# 	2.根据研究区域内日降水量大于区域强降水阈值Rs（30mm）的相邻站点中的最大、最小的经纬度绘制矩形，
# 	矩形中心到四条边的距离扩大一倍的大矩形范围内的平均日降水量超过阈值Rt（研究区域雨季气候平均日降水量加上半个标准差）。
#     :param pre_baoyu:降水数据数组，横轴时间，纵轴站点，当降水大于等于30为1，反之为0
#     :param i: 第i年
#     :param j: 第j天
#     :return: 返回前两个条件是否满足，满足返回1，不满足返回0
#     """
#     sta_baoyu = sta[np.where(pre_baoyu[i * days + j])] # 找到暴雨站点
#     sta_valid_distance = np.zeros((len(sta_baoyu), len(sta_baoyu))) # 创建统计暴雨站点距离是否满足的数组
#     # 计算暴雨站点距离
#     for m in range(len(sta_baoyu)):
#         for h in range(len(sta_baoyu)):
#             lon1, lat1 = station[station['sta'] == sta_baoyu[m]]['lon'].values, \
#                          station[station['sta'] == sta_baoyu[m]]['lat'].values
#             lon2, lat2 = station[station['sta'] == sta_baoyu[h]]['lon'].values, \
#                          station[station['sta'] == sta_baoyu[h]]['lat'].values
#             distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
#             # print(lon1)
#             # 当距离满足时数组值为1
#             if distance <= 350:
#                 sta_valid_distance[m, h] = 1
#                 #print(np.max(np.sum(sta_valid_distance, axis=0)),len(sta) * 2 * 0.01)
#     try:
#         # 判断相邻站点（距离≤350km）数≥4个站点
#         if np.max(np.sum(sta_valid_distance, axis=0)) >= 2:#len(sta) * 2 * 0.01:
#             # print(sta_baoyu[sta_valid_distance[find_max_position(np.sum(sta_valid_distance, axis=0))] == 1])
#             sta_day_baoyu = sta_baoyu[sta_valid_distance[find_max_position(np.sum(sta_valid_distance, axis=0))] == 1]
#             sta_day_baoyu_data = station[station['sta'].isin(sta_day_baoyu)]
#             lon_min, lon_max = np.min(sta_day_baoyu_data['lon'].values), np.max(sta_day_baoyu_data['lon'].values)
#             lat_min, lat_max = np.min(sta_day_baoyu_data['lat'].values), np.max(sta_day_baoyu_data['lat'].values)
#             lon_2max = (lon_max + lon_min) / 2 + (lon_max - lon_min)
#             lon_2min = (lon_max + lon_min) / 2 - (lon_max - lon_min)
#             lat_2max = (lat_max + lat_min) / 2 + (lat_max - lat_min)
#             lat_2min = (lat_max + lat_min) / 2 - (lat_max - lat_min)
#             sta_quyu = station[
#                 (station['lon'] <= lon_2max) & (station['lon'] >= lon_2min) & (station['lat'] <= lat_2max) & (
#                         station['lat'] >= lat_2min)]['sta'].values
#             sta_quyu = [str(num) for num in sta_quyu]
#             # print(sta_quyu)
#             print(pre1[sta_quyu].iloc[i * days + j].values)
#             # 矩形中心到四条边的距离扩大一倍的大矩形范围内的平均日降水量超过阈值Rt
#             if np.nanmean(pre1[sta_quyu].iloc[i * days + j].values) >= yuzhi: # 研究区域雨季气候平均日降水量加上半个标准差
#                 return 1, 1
#             else:
#                 return 1, 0
#         else:
#             return 0, 0
#     except ValueError as e:
#         return 0, 0
#
#
# def persistent_rainstorm_index3(pre_day, pre_baoyu, i, j):
#     """
#     3.（3）研究区域内日降水量大于区域强降水阈值Rs的站点至少有一站与前一天日降水量大于Rs的站点距离≤200km或区域内较大雨区
#     （超过雨季气候平均值加1倍标准差）与前一天的较大雨区重合率大于20%。
#     :param pre_day:
#     :param pre_baoyu:
#     :param i:
#     :param j:
#     :return:满足第三个条件返回1，否则返回0
#     """
#     if i * days + j < days * (i + 1) - 1:
#         sta_baoyu = sta[np.where(pre_baoyu[i * days + j])]
#         sta_baoyu_t = sta[np.where(pre_baoyu[i * days + j + 1])]
#         n1 = sta[np.where(pre_day >= yuzhi_1)]
#         n2 = sta[np.where(pre_arr[i * days + j + 1, :] >= yuzhi_1)]
#         # 原方案
#         # if (len(sta_baoyu) != 0) & (len(sta_baoyu_t) != 0):
#         #     common_elements = np.intersect1d(sta_baoyu, sta_baoyu_t)
#         #     # print(common_elements, sta_baoyu, sta_baoyu_t)
#         #     # print(common_elements)
#         #     if common_elements >= 1:
#         #         return 1
#         #     else:
#         #         return 0
#         # 8.10改方案
#         if (len(sta_baoyu) != 0) & (len(sta_baoyu_t) != 0):
#             sta_valid_distance_1 = np.zeros((len(sta_baoyu), len(sta_baoyu_t)))
#             for m in range(len(sta_baoyu)):
#                 for h in range(len(sta_baoyu_t)):
#                     lon1, lat1 = station[station['sta'] == sta_baoyu[m]]['lon'].values, \
#                                  station[station['sta'] == sta_baoyu[m]]['lat'].values
#                     lon2, lat2 = station[station['sta'] == sta_baoyu_t[h]]['lon'].values, \
#                                  station[station['sta'] == sta_baoyu_t[h]]['lat'].values  # !!!!
#                     distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
#                     # print(lon1)
#                     if distance <= 200:
#                         sta_valid_distance_1[m, h] = 1
#             if np.sum(sta_valid_distance_1) >= 1:
#                 return 1
#             else:
#                 return 0
#         elif (len(n1) != 0) & (len(n2) != 0):
#             common_elements_1 = np.intersect1d(n1, n2)
#             # print(len(common_elements_1), len(n1), len(n2), np.min([len(n1), len(n2)]))
#             if len(common_elements_1) / np.min([len(n1), len(n2)]) >= 0.2:
#                 return 1
#             else:
#                 return 0
#         else:
#             return 0
#     else:
#         return 0
# #another method
# days, yrs = 123, 60
# # data1 = {'datetime':df235['datetime'].values,'58235':df235['pre'].values,'58237':df237['pre'].values,'58238':df238['pre'].values,'58339':df339['pre'].values,'58340':df340['pre'].values}#[,df237['pre'].values,df238['pre'].values,df339['pre'].values,df340['pre'].values]
# # df1 = pd.DataFrame(data1)
# # df1.to_csv(r'D:\pythonProject5\NJ_Storm\5_station\merged_data.csv',index=False)
#
# pre1 = pd.read_csv(r'D:\pythonProject5\NJ_Storm\5_station\merged_data.csv')
# pre_baoyu = np.zeros((days * yrs, 5)) # 判断是否暴雨数组
# #pre = pd.read_csv('data/南方地区4-9月降水合并(1960-2022).csv', na_values=[np.nan])
# print(np.where(np.isnan(pre1.iloc[:, 1:].values)))
# pre_arr = pre1.iloc[:, 1:].values  # 提取后的时间×站点的数组，降水数组
# pre_arr[np.where(np.isnan(pre1.iloc[:, 1:].values))] = 0
# print(np.where(np.isnan(pre_arr)))
#
# pre_mean = np.nanmean(pre1.iloc[:, 1:].values, axis=1)
# print(pre_mean)
# # pre_ji_mean = pre_mean.reshape((60, 92)).mean(1)
# yuzhi = np.nanmean(pre_mean) + 0.5 * np.nanstd(pre_mean)
# yuzhi_1 = np.nanmean(pre_mean) + np.nanstd(pre_mean)
# print(np.nanmean(pre_mean), np.nanstd(pre_mean), yuzhi, yuzhi_1)
#
# Rs = 25 # 设定暴雨阈值
# pre_baoyu[pre_arr >= Rs] = 1   # !!!!
# # 统计三个条件是否满足，index1_gather，index2_gather，index3_gather
# index1_gather = np.zeros(days * 60)
# index2_gather = np.zeros(days * 60)
# index3_gather = np.zeros(days * 60)
#
# for i in np.arange(yrs):
#     for j in np.arange(days):
#         pre_day = pre_arr[i * days + j, :]
#         index1, index2 = persistent_rainstorm_index1(pre_baoyu, i, j)
#         index3 = persistent_rainstorm_index3(pre_day, pre_baoyu, i, j)
#
#         index1_gather[i * days + j] = index1
#         index2_gather[i * days + j] = index2
#         if i * days + j < (i + 1) * days - 1:
#             index3_gather[i * days + j + 1] = index3
#         print(index1, index2, index3)
# # 统计三个指标，以备后续事件判断
# df = pd.DataFrame()
# df['index1'] = index1_gather
# df['index2'] = index2_gather
# df['index3'] = index3_gather
# df.to_csv(r'D:\pythonProject5\NJ_Storm\5-8_25_index.csv',index=False)
# #df.to_csv(r'D:\pythonProject5\NJ_Storm\区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv', index=False)
#
# # 增加一列index_day，判断区域强降水日或是区域强降水持续日
# #data = pd.read_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv')
# data = pd.read_csv(r'D:\pythonProject5\NJ_Storm\5-8_25_index.csv')
# index1 = data['index1'].values
# index2 = data['index2'].values
# index3 = data['index3'].values
# index_day = np.zeros(days * 60)
# # 若当日满足以上（1）、（2）两个条件则确定为一个区域强降水日。
# for i in range(days * 60):
#     if (index1[i] == 1) & (index2[i] == 1):
#         index_day[i] = 1
# # 若当日同时满足以上（1）、（2）、（3）三个条件，并且前一日满足以上（1）、（2）两个条件，则把当日确定为一个区域强降水持续日。
# for i in range(days * 60):
#     if (i > 0) & (index1[i] == 1) & (index2[i] == 1) & (index3[i] == 1) & (index1[i - 1] == 1) & (index2[i - 1] == 1):
#         index_day[i] = 2
# data['index_day'] = index_day
# print(data)
# data.to_csv(r'D:\pythonProject5\NJ_Storm\5-8_25_index.csv',index=False)
# #data.to_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv', index=False)
#
# # 选出区域持续性强降水过程
# #pre_iii = pd.read_csv('data/区域4-9月持续性强降水定义指标(9.13 Rs=30 1960-2022).csv')
# pre_iii = pd.read_csv(r'D:\pythonProject5\NJ_Storm\5-8_25_index.csv')
# data = pre_iii['index_day'].values
# # 存储区域强降水过程的起始索引和持续天数
# processes = []
#
# i = 0
# while i < len(data):
#     if data[i] == 1:  # 遇到强降水日
#         start_index = i
#         duration = 1
#
#         # 查找强降水日后的连续强降水持续日
#         j = i + 1
#         while j < len(data) and data[j] == 2:
#             duration += 1
#             j += 1
#
#         # 如果连续强降水持续日大于等于2天，添加为区域持续性强降水过程
#         if duration >= 3:
#             processes.append((start_index, duration))
#
#         # 更新循环索引
#         i = j
#     else:
#         i += 1
#
# # 输出区域持续性强降水过程
# # date_range = pd.date_range(start='1960-01-01', end='2019-12-31', freq='D')
# # 打开文件
# file = open("output(25).txt", "w+")
# Rs = 25
# baoyu_start = []
# baoyu_end = []
# baoyu_day1_sta = []
# baoyu_pre = []
# baoyu_pre_stre = []
# baoyu_day = []
# baoyu_area = []
# xuhao = []
# baoyu_time = []
# baoyu_day_sta = []
# baoyu_day_pre = []
# sta_num = []
# baoyu_range = []
# baoyu_xxxx = []
# xxx = 0
# for process in range(len(processes)):
#     start_index, duration = processes[process]
#     # print(pre['datetime'][start_index], pre['datetime'][start_index + duration - 1],
#     #       sta[np.where(pre_arr[start_index] >= Rs)])
#     # print(f"区域持续性强降水过程起始索引：{start_index}，持续天数：{duration}")
#     # baoyu_start.append(pre['datetime'][start_index])
#     # baoyu_end.append(pre['datetime'][start_index + duration - 1])
#     # baoyu_day1_sta.append(list(sta[np.where(pre_arr[start_index] >= Rs)]))
#     sta_baoyu_sj = []
#     sta_baoyu_sj_1 = []
#     for i in range(duration):
#         # sta_baoyu_jh = sta_baoyu_jh + list(sta[np.where(pre_arr[start_index + i] >= Rs)])
#         # print(list(sta[np.where(pre_arr[start_index + i] >= Rs)]))
#         sta_baoyu_jh = list(sta[np.where(pre_arr[start_index + i] >= Rs)])
#         # sta_baoyu_jh_1 = list(sta[np.where(pre_arr[start_index + i] >= 50)])
#         print(f'第{i + 1}日站点', sta_baoyu_jh, file=file)
#         # print(sta_baoyu_jh_1)
#         sta_baoyu_jh = [str(num) for num in sta_baoyu_jh]
#         # sta_baoyu_jh_1 = [str(num) for num in sta_baoyu_jh_1]
#         # print(pre[sta_baoyu_jh])
#         print(f'第{i + 1}日降水', pre1[sta_baoyu_jh].iloc[start_index + i].values, file=file)
#         print(f'第{i + 1}日降水平均', np.nanmean(pre1[sta_baoyu_jh].iloc[start_index + i].values), file=file)
#         # print(np.nanmean(pre[sta_baoyu_jh_1].iloc[start_index + i].values))
#         # print(np.nanmean(pre[sta_baoyu_jh].iloc[start_index + i].values))
#         sta_baoyu_sj.append(np.nanmean(pre1[sta_baoyu_jh].iloc[start_index + i].values))
#         # sta_baoyu_sj_1.append(np.nanmean(pre[sta_baoyu_jh_1].iloc[start_index + i].values))
#     print(pre1['datetime'][start_index], '事件逐日降水', sta_baoyu_sj, '平均降水', np.mean(sta_baoyu_sj), file=file)
#     print('-------------------------------', file=file)
#     # print(pre['datetime'][start_index], sta_baoyu_sj_1)
#     if np.mean(sta_baoyu_sj) >= 50:
#         sta_baoyu_sj_2 = []
#         xxx += 1
#
#         #  完整事件输出
#         for j in range(duration):
#             sta_baoyu_jh_2 = list(sta[np.where(pre_arr[start_index + j] >= Rs)])
#             sta_baoyu_jh_3 = [str(num) for num in sta_baoyu_jh_2]
#             xuhao.append(xxx)
#             baoyu_time.append(pre1['datetime'][start_index + j])
#             baoyu_xxxx.append(start_index + j)
#             baoyu_day_sta.append(sta_baoyu_jh_2)
#             sta_num.append(len(sta_baoyu_jh_2))
#             if len(sta_baoyu_jh_2) > 10:
#                 baoyu_range.append('大范围')
#             else:
#                 baoyu_range.append('小范围')
#             baoyu_day_pre.append(np.nanmean(pre1[sta_baoyu_jh_3].iloc[start_index + j].values))
#             #baoyu_area.append(np.sum(station[station['station'].isin(sta_baoyu_jh_2)]['权重'].values) * nanfang_area)
#             print(sta_baoyu_jh_2)
#
# file.close()
#
# df_day = pd.DataFrame()
# df_day['xuhao'] = xuhao
# df_day['baoyu_time'] = baoyu_time
# df_day['baoyu_xxxx'] = baoyu_xxxx
#
# df_day['baoyu_day_sta'] = baoyu_day_sta
# df_day['sta_num'] = sta_num
# df_day['baoyu_day_pre'] = baoyu_day_pre
# #df_day['baoyu_area'] = baoyu_area
# df_day['baoyu_range'] = baoyu_range
# df_day.to_csv(r'D:\pythonProject5\NJ_Storm\5-8_25_event.csv',index=False)
# #df_day.to_csv('data/4-9月持续性暴雨统计(9.13 Rs=30 1960-2022).csv', index=False)