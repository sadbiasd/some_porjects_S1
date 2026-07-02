from xgrads import CtlDescriptor
import numpy as np
import pandas as pd
from xgrads import open_CtlDataset

ctl = CtlDescriptor(file='D:/Meteorological data/TA1960-2020.ctl')
print(ctl)

dset = open_CtlDataset('D:/Meteorological data/TA1960-2020.ctl')
print(dset)

sta_1945 = np.loadtxt('STATION1945.txt')
sta_1945 = pd.DataFrame(sta_1945)
sta_1945.columns = ['station', 'lat', 'lon', 'altitude', 'x']
# print(sta_1945)

nanjing_sta = pd.read_excel("D:\\laptop\\station\\station_area.xls")
nanjing_sta = nanjing_sta.sort_values(by='F1')
# print(nanjing_sta)

index_numbers = sta_1945[sta_1945['station'].isin(nanjing_sta['F1'])].index.tolist()
index_dict = {station: index for station, index in zip(sta_1945.loc[index_numbers, 'station'], index_numbers)}
print(index_dict)

dates_list = [
    pd.date_range(
        start=f'{year}-06-01 00:00:00',
        end=f'{year}-08-31 23:00:00',
        freq='H'
    )
    for year in range(1980, 2021)
]
dates = dates_list[0].append(dates_list[1:])

pre_nanjing_4_sta = pd.DataFrame()
for station, index in index_dict.items():
    station = int(station)

    pre_station = dset.r.values[:, :, 0, index]
    pre_station = pre_station.flatten()
    pre_station = pd.DataFrame(pre_station, index=dates, columns=[station])

    if station == 58237:
        pre_nanjing_4_sta = pre_station

    else:
        pre_nanjing_4_sta = pd.concat([pre_nanjing_4_sta, pre_station], axis=1)

print(pre_nanjing_4_sta)
#pre_nanjing_4_sta.to_excel('4_sta_1980-2020_hourly.xlsx')




