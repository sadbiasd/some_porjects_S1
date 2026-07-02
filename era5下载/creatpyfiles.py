import calendar
fin = open("uwnd.daily.1979_cdsapi.py", "rt")
#output file to write the result to
for yr in range(2021,2025):
    fout1 = open("/data1/data/ERA5-daily/pressure_levels/uwnd/%04d/downloadlist.bsh"%yr,"wt")
    for mnth in range(6,8):
        for days in range(1,calendar.monthrange(yr,mnth)[1]+1):
            fout1.write("echo uwnd.daily%04d%02d%02d.py\npython3 uwnd.daily%04d%02d%02d.py\nrm era5.uwnd.%04d%02d%02d\(copy\).nc\n"%(yr,mnth,days,yr,mnth,days,yr,mnth,days))
            fout = open("/data1/data/ERA5-daily/pressure_levels/uwnd/%04d/uwnd.daily%04d%02d%02d.py"%(yr,yr,mnth,days), "wt")
            for line in fin:
                fout.write(line.replace("'year':'yr','month':'mnth','day':'days',","'year':'%04d','month':'%02d','day':'%02d',"%(yr,mnth,days))
                               .replace("output_filename = 'era5.uwnd.{yr}{mnth}{days}(copy).nc'","output_filename = 'era5.uwnd.%04d%02d%02d(copy).nc'" % (yr, mnth, days))
                               .replace("daily_mean_filename = 'era5.uwnd.{yr}{mnth}{days}.nc'","daily_mean_filename = 'era5.uwnd.%04d%02d%02d.nc'" % (yr, mnth, days)))
            fout.close()
            fin.seek(0,0)
    fout1.close()
fin.close()
