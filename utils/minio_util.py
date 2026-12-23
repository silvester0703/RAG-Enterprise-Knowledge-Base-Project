#【minio客户端工具】

import os, logging
from dotenv import load_dotenv
from minio import Minio

# 日志能力
from utils.logging_util import setup_logging
logger = logging.getLogger(__file__)
setup_logging()

load_dotenv()

# 全局代码直接创建好客户端放着：导入的时候就执行了
try:
    client = Minio(
        os.getenv("MINIO_ENDPOINT"),        
        access_key=os.getenv("MINIO_ACCESS_KEY"),
        secret_key=os.getenv("MINIO_SECRET_KEY"),
        secure=False
    )
    found = client.bucket_exists(os.getenv("MINIO_BUCKET_NAME"))
    if not found:
        client.make_bucket(os.getenv("MINIO_BUCKET_NAME"))
except Exception as ex:
    logger.error(f"Minio客户端生成失败！{ex}")
    client = None

# 获取方法
def get_minio_client():
    return client