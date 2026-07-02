import os
for i in [2021]:
    with open(f"download{i}-{i+5}.bsh", "w") as downloadlist_file:

        for year in range(i, i+5):
            downloadlist_file.write(f"cd /data1/data/ERA5-daily/pressure_levels/uwnd/{year}/\n")
            downloadlist_file.write(f"sh /data1/data/ERA5-daily/pressure_levels/uwnd/{year}/downloadlist.bsh\n")
            print(f"在 download.bsh 文件中写入：python3 {year}/downloadlist.bsh")

print("完成：downloadlist.bsh 文件创建并写入内容。")

