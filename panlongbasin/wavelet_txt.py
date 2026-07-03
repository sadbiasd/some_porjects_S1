# -*- coding: utf-8 -*-
import re
import os
from glob import glob
from docx import Document
from docx.shared import Inches, Pt, RGBColor
# from templatecombine import *
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.enum.text import WD_COLOR_INDEX




stn =[u'60403500-昆明'] #u'安宁市',u'呈贡区',u'东川区',u'富民县',u'官渡区',u'红河流域',u'金沙江',u'晋宁区',u'禄劝彝族苗族自治县',u'南盘江',u'盘龙区',u'清水海水库流域',
       #u'石林彝族自治县',u'松华坝水库流域',u'嵩明县',u'五华区',u'西山区',u'寻甸回族彝族自治县',u'阳宗镇',u'宜良县',u'云龙水库流域'


def wavelets():
       # info = np.loadtxt(info_path)
       with open(info_path,'r') as t:
              lines=t.readlines()
              l=[]
              # print(lines)
              for im,line in enumerate(lines):
                     im+=1
                     line1=r'^(?:有)+\d+(?:年)$'
                                          # for im in range(1,13):
                     # for line in lines:
                     match=re.match(line1,line)
                     if match:
                           txt1=u'%d月'%(im)+u'的周期'+line
                           l.append(txt1)
                           # print(txt)
       # print(l)
       txt=''.join(str(i)for i in l)
       # print(txt)
              # print(i)
       pp = document.add_paragraph(u'%d.'%(ist)+stname[9:] + u'1-12月面雨量的小波检验周期分析图，可以直接通过分析图。'+txt+u'其他月份就无明显周期。', style="Normal")
       # document.add_page_break()
       # print(pp)
document=Document()
data_dir = os.path.join(os.getcwd(), './昆明runoff(1)/')
for ist,stname in enumerate(stn):
       info_path = data_dir + stname + 'mnth_view_wavelet.txt'
       wavelets()



def change_points():
       # info = np.loadtxt(info_path)
       with open(info_path1,'r') as t:
              lines=t.readlines()
              l=[]
              # print(lines)
              for im,line in enumerate(lines):
                     im+=1
                     line1=r'^(?:有)+\d+(?:年)$'
                                          # for im in range(1,13):
                     # for line in lines:
                     match=re.match(line1,line)
                     if match:
                           txt1=u'%d月的突变在'%(im)+line
                           l.append(txt1)
                           # print(txt)
       # print(l)
       txt=''.join(str(i)for i in l)
       # print(txt)
              # print(i)
       pp = document.add_paragraph(u'%d.'%(ist)+stname[9:] + u'1-12月流量的Mann-Kendall突变检验图。具体突变情况是，'+txt+u'其他月份无明显突变。', style="Normal")
       # document.add_page_break()
       # print(pp)
document=Document()
data_dir = os.path.join(os.getcwd(), './昆明runoff(1)/')
for ist,stname in enumerate(stn):
       info_path = data_dir + stname + 'mnth_view_wavelet.txt'
       wavelets()
       info_path1=data_dir + stname + 'mnth_view_change-point.txt'
       change_points()

document.save('demo-4.4-km2.docx')
exit()

