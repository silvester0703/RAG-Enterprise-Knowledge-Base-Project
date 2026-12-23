#【如何将图片上传minio】

from minio import Minio
from minio.error import S3Error


# 封装方法
def main():
    # 创建客户端
    client = Minio(
        "localhost:9000",         #端口9001是网页，9000才是API
        access_key="minioadmin",
        secret_key="minioadmin",
        secure=False
    )

    # 文件
    source_file = r"Y:\\rag\\output\\万用表RS-12的使用\\auto\\images\8eb1e59b1e3f5e200f6d947da47dcd767fe061b91e72b1ba5325869677dcdad2.jpg"

    # 目标
    bucket_name = "my-test"
    destination_file = "rs12.jpg"

    # 是否可以访问
    found = client.bucket_exists(bucket_name)
    if not found:
        # 创建一个
        client.make_bucket(bucket_name)

    # 上传
    client.fput_object(bucket_name, destination_file, source_file)
    print("图片上传成功！")


# 运行
if __name__=="__main__":
    try:
        main()
    except S3Error as ex:
        print(f"Error: {ex}")