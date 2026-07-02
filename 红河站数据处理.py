# -*- coding:utf-8 -*-
import os

import pandas as pd
import numpy as np


def random_list_generation(raw_l, requirement, df_num):
    random_list1 = np.random.uniform(0,1,len(raw_l))
    random_list1 = np.array([float(f"{x:.2f}") for x in random_list1])
    if requirement == 0:
        for i in range(len(raw_l)):
            if raw_l[i] == 0:
                random_list1[i] = 0
            elif 10000 <= raw_l[i] <= 99999:
                random_list1[i] = 0
            elif raw_l[i] == 999:
                random_list1[i] = 0
    elif requirement == 1:
        for i in range(len(raw_l)):
            if 10000<= raw_l[i] <= 99999:
                random_list1[i] = 0
    if df_num == 0:
        random_list2 = [i1 if (10000 <= i1 <= 99999) or (i1==999) else i1/10 for i1 in raw_l] + random_list1
        return random_list2, random_list1
    elif df_num == 1:
        random_list2 = [i1 for i1 in raw_l] + random_list1
        return random_list2, random_list1

# df = pd.read_csv(r'E:\pythonProject5\红河站\56975_pre.csv', names=['区站号','纬度','经度','海拔','年','月','日','1','2','日降水量','3','4','5'])
#
# df.drop(['区站号','纬度','经度','海拔','1','2','3','4','5'],axis=1,inplace=True)
# df = df[df['年'].isin([yri for yri in range(2000,2020)])]
# df['日降水量'], random_l = random_list_generation(df['日降水量'].values,0,0)
# print(df['日降水量'])
#
# df1 = pd.read_csv(r'E:\pythonProject5\红河站\云南地区降水\56975.csv')
# print(df1)
# df1['rainfall'], random_l1 = random_list_generation(df1['rainfall'].values,0,1)
#
# df = pd.concat([df['日降水量'], df1['rainfall']])
# time_range_ = pd.date_range(start='2000-01-01', end='2022-12-31',freq='1d')
# df.index = time_range_
# df.index.name = 'date'
# df.name = '日降水量'
# df.to_csv(r'E:\pythonProject5\红河站\2000-2022日降水量.csv', encoding='gbk')
# print(df)
#
# random_l2 = np.concatenate([random_l, random_l1])
# random_df = pd.DataFrame(random_l)
# random_df.to_csv(r'E:\pythonProject5\红河站\日降水量随机数序列.csv')

# df.drop(['区站号','纬度','经度','海拔','1','2','3','4','5'],axis=1,inplace=True)
# df['日降水量'], random_l = random_list_generation(df['日降水量'].values,0)
# df.to_csv(r'E:\pythonProject5\红河站\日降水量.csv', encoding='gbk')
# print(df)
# random_df = pd.DataFrame(random_l)
# random_df.to_csv(r'E:\pythonProject5\红河站\日降水量随机数序列.csv')


file_dir_ = 'E:\pythonProject5\stadata_yunnan\云南风速'
file_l = os.listdir(file_dir_)
file_dir2 = r'E:\pythonProject5\stadata_yunnan\wspd'
for fi in file_l:
    sta_num = fi.split('.')[0]
    if fi == '56975.csv':
        #df = pd.read_csv(os.path.join(file_dir_, fi), encoding='gbk')
        continue
    else:
        df1 = pd.read_csv(os.path.join(file_dir_, fi))
        df1['time'] = pd.to_datetime(df1['time'])
        #time_range1 = pd.date_range(start='2020-01-01', end='2022-12-31',freq='1d')

        df2 = pd.read_csv(os.path.join(file_dir2, fi),names=['区站号','纬度','经度','海拔','年','月','日','rainfall','1','2','3','4','5','6','7','8','9'])
        df2.drop(['区站号', '纬度', '经度', '海拔',  '1','2','3','4','5','6','7','8','9'], axis=1, inplace=True)
        df2 = df2[df2['年'].isin([yri for yri in range(2000,2020)])]
        df2['rainfall'], random_l2 = random_list_generation(df2['rainfall'].values,1,0)
        #print(df2['rhum'])

        df1['obs_wspd'], random_l1 = random_list_generation(df1['obs_wspd'],1,1)

        df2 = pd.concat([df2['rainfall'], df1['obs_wspd']])
        time_range1 = pd.date_range(start='2000-01-01', end='2019-12-31',freq='1d')
        time_range_ = time_range1.union(df1['time'])
        print(time_range_)
        df2.index = time_range_
        df2.index.name = 'date'
        df2.name = 'obs_wspd'
        df2.to_csv(os.path.join('E:\pythonProject5\stadata_yunnan\stadata_yunnan1217\云南地区风速', fi))

        random_df = pd.DataFrame(np.concatenate([random_l2, random_l1]))
        random_df.to_csv(os.path.join(r'E:\pythonProject5\stadata_yunnan\stadata_yunnan1217\wspd序列', '%s.csv' % (sta_num)))

    #if df.columns[1] == 'rainfall':
        # df['rainfall'], random_l = random_list_generation(df['rainfall'],0,1)
        # df.to_csv(os.path.join('E:\pythonProject5\stadata_yunnan\stadata_yunnan1216\云南地区降水', fi), index=False)
        # random_df = pd.DataFrame(random_l)
        # random_df.to_csv(os.path.join(r'E:\pythonProject5\stadata_yunnan\stadata_yunnan1216\pre序列', '%s.csv' % (sta_num)))
    # elif df.columns[1] == '日降水量':
    #     df['日降水量'], random_l = random_list_generation(df['日降水量'],0,1)
    #     df.to_csv(os.path.join('E:\pythonProject5\stadata_yunnan\stadata_yunnan1216\云南地区降水', fi), index=False)
    #     random_df = pd.DataFrame(random_l)
    #     random_df.to_csv(os.path.join(r'E:\pythonProject5\stadata_yunnan\stadata_yunnan1216\pre序列', '%s.csv'%(sta_num)))

#l = [56444, 56533, 56543, 56548, 56651, 56684, 56739, 56748, 56751, 56778, 56856, 56875, 56886, 56946, 56951, 56954, 56964, 56966, 56969, 56975, 56977, 56991]
