作业三源文件

编译 PDF
在解压目录中用 XeLaTeX 编译 241880334_闵振昌_作业三.tex 两次。
文档使用 ctex 宏包。assets 目录已包含报告引用的四张图。

复现实验
在 Python 3.13 环境中运行以下命令：

python -m pip install -r requirements.txt
python hw3_experiments.py

脚本将更新 assets 下的图，并在终端输出各组实验的指标。
