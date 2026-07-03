import random
import numpy as np
import pandas as pd
import statsmodels.tsa.api as sm
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
# from statsmodels.graphics.tsaplots import plot_diagnostics
import matplotlib.pyplot as plt
from scipy.stats import shapiro
from scipy.stats import skew
import sys
sys.path.append(r'C:\ProgramData\anaconda3\Lib\site-packages')


pre1=[1264.90,1446.80,937.50,1490.00,1048.50,1196.20,1181.80,961.60,1035.20,744.10,1595.10,1300.10,1178.40,589.25,
996.30,956.10,1289.90,863.16,916.66,1142.20,870.48,1017.83,878.47,868.63,664.94,
1067.35,943.66,858.74,1042.48,822.54,912.31,793.38,1167.75,823.89,808.65,973.27,1166.41,1148.64,900.42,1210.60,758.24,1011.16,
1080.10,897.97,1031.25,1137.44,769.37,1032.89,781.46,932.53,976.45,849.03,974.37,770.58,1066.53,813.91,987.48,1117.44,727.29,
778.53,770.05,992.58,1016.58,625.87,838.59,1112.04,968.10,899.15,1096.37,1004.27,1152.78,889.91,1033.89,949.54,823.77,1019.64,963.08,
838.26,1003.33,1002.12,645.39,821.46,582.19,777.13,863.36,944.77,1071.63,945.56,1054.95,986.30,808.52,787.76,899.44,933.51]
years=[i for i in range(1929,2023)]
# ln=[random.random()for _ in range(len(pre1))]
# pre=[pre1[i]-ln[i]for i in range(len(pre1))]

#AR1
model1 = AutoReg(pre1, lags=2).fit()
resid1=model1.resid

sta1,p_value1=shapiro(resid1)
# print(p_value1)

# theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(pre1)))
# resid_quantiles = np.percentile(resid1, np.linspace(1, 99, len(pre1)))
# plt.figure(figsize=(6,6))
# plt.plot(theoretical_quantiles,resid_quantiles,'o')#fit=True
# plt.plot([-2, 2], [-2, 2],linestyle='dashed', color='r')  # 绘制参考线
# plt.show()

pre_pre1=model1.predict()
pre_pre1=[]
for i in range(2,len(pre1)+2):
    pre_pre=model1.predict(start=i,end=i)
    pre_pre1.append(round(pre_pre.tolist()[0],2))

# print(pre_pre1)
#MA(1)
# prec=np.array(pre1)
#
# window=5
# rolling=np.convolve(prec,np.ones(window)/window,mode='valid')
model3=ARIMA(pre1,order=(0,0,4)).fit()

resid3 = model3.resid
sta3,p_value3=shapiro(resid3)
# print(p_value3)

pre_pre3=[]
for i in range(len(pre1)):
    pre3=model3.predict(start=i,end=i)
    pre_pre3.append(pre3[0])
#
# print(pre_pre3)
#
#
#ARMA
model4=ARIMA(pre1,order=(2,0,4)).fit()
resid4=model4.resid

sta4,p_value4=shapiro(resid4)
# print(p_value4)
pre_pre4=[]
for i in range(len(pre1)):
    pre4=model4.predict(start=i,end=i)
    pre_pre4.append(round(pre4[0],2))
# print(pre_pre4)

mean0=np.mean(pre1)
std0=np.std(pre1)
cv0=std0/mean0
cs0=skew(pre1)
r30=sm.stattools.acf(pre1,nlags=3)


mean1=np.mean(pre_pre1)
std1=np.std(pre_pre1)
cv1=std1/mean1
cs1=skew(pre1)
r31=sm.stattools.acf(pre_pre1,nlags=3)


mean3=np.mean(pre_pre3)
std3=np.std(pre_pre3)
cv3=std3/mean3
cs3=skew(pre_pre3)
r33=sm.stattools.acf(pre_pre3,nlags=3)


mean4=np.mean(pre_pre4)
std4=np.std(pre_pre4)
cv4=std4/mean4
cs4=skew(pre_pre4)
r34=sm.stattools.acf(pre_pre4,nlags=3)

print(mean0,mean1,mean3,mean4)
print(std0,std1,std3,std4)
print(cv0,cv1,cv3,cv4)
print(cs0,cs1,cs3,cs4)
print(r30,r31,r33,r34)


plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False
plt.figure(figsize=(12,8))
plt.plot(years,pre_pre1,label='AR(2)',color='blue')
plt.plot(years,pre_pre3,label='MR(4)',color='cyan')
plt.plot(years,pre_pre4,label='ARMA(2,4)',color='lime')
plt.plot(years,pre1,label='Measured',color='black')
plt.legend()
plt.xlabel('年份',fontsize=16)
plt.ylabel('年降水量/mm',fontsize=16)
plt.title('昆明年降水结果比较',fontsize=16)
plt.show()





