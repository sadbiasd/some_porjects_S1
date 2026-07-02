import os

# 创建文件夹
for year in range(2024, 2025):
    folder_name = str(year)
    os.makedirs(folder_name)
    print(f"创建文件夹：{folder_name}")

    # # 在文件夹中创建空的 downloadlist.bsh 文件
    with open(f"{folder_name}/downloadlist.bsh", "w") as bsh_file:
         pass
         print(f"创建空的 download_list.bsh 文件：{folder_name}/download_list.bsh")

print("完成：文件夹和文件创建完毕。")
