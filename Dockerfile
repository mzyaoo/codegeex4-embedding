#FROM python:3.9
FROM uhub.service.ucloud.cn/tianqi/cgx-lib-x-python39:latest

# 设置工作目录
WORKDIR /app

# 安装基础依赖
RUN apt-get update && \
    apt-get install -y git curl unzip && \
    pip install --upgrade pip

# 拷贝主程序和依赖
COPY main.py requirements.txt ./

COPY main.py requirements.txt ./

COPY service/ ./service/

# 拷贝配置文件到 config 目录（保持路径 config/config.json）
COPY config/config.json ./config/config.json

# 拷贝模型目录（embedding + rerank）
COPY model/ ./model/

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 暴露端口
EXPOSE 28080

# 启动服务
CMD ["python", "main.py"]