# 在python中，可以使用nineru转换读取的内容
# 然后用subprocess启动一个终端命令线程来执行转换
# 最终将转换的内容写出物理文件保存

#【主要针对pdf文档，其他文件看前面的案例】
# Mineru文件转换时，需要模型，先读本地缓存，缓存没有就会去官网下载
# 连不上外网的，下载不到。
# 我们就借助环境变量配置默认 魔搭社区 去下载
# 也可以手动命令下载：
# > mineru-models-download -s modelscope -m pipeline

# 转换保存文件命令：
# > mineru -p <文件源> -o <目标源> -b pipeline



import os
import subprocess

# 必须拷贝一下，否则子线程丢失path路径的
env = os.environ.copy()
# 首次运行自动下载
env.setdefault("MINERU_MODEL_SOURCE", "modelscope")


# 创建子线程
proc = subprocess.Popen(
    [
        "mineru",
        "-p",
        "Y:\\rag\\knowledge_base\\sample.txt",
        "-o",
        "Y:\\rag\\output",
        "-b",
        "pipeline"
    ],
    env=env,                    #定义的环境配置
    stdout=subprocess.PIPE,     #获取子进程标准输出
    stderr=subprocess.STDOUT,   #将子进程错误合并到标准输出里面
    text=True,                  #字符串文本格式
    encoding="utf-8",           #编码
    errors="replace",           #错误替换
    bufsize=1                   #缓冲区 1字节    
)


# 在进程中执行，输出内容再控制台显示一下
for line in proc.stdout:
    print(line, end="", flush=True)


# 获取状态码：0就是没问题
code = proc.wait()#等进程结束
print(f"mineru命令执行的状态码：{code}")



# 控制台命令>  python 02-mineru_subprocess.py

# 生成：
# output/sample/auto/
#   images/ ----》pdf中的所有图片