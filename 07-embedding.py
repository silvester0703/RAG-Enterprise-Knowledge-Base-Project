# Embedding 向量
# 具体开发过程中，为了提高最终的 召回率 和 准确率，需要【稠密向量】和【稀疏向量】
# 模型：
#   bge-m3：两种都能生成，1024维
#   beg-base-zh：只能生成稠密，768维

# 需要安装
# pip install -U numpy

# 导入模块
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

# 创建实例
bge_m3 = BGEM3EmbeddingFunction(
    model_name="./model/bge-m3"
)

# 数据
docs = [
    "我喜欢吃苹果",
    "我喜欢打游戏",
    "我喜欢喝可乐"
]

# 转换
embedding = bge_m3.encode_documents(docs)


# 稠密向量
print( embedding['dense'][0].tolist() )

# 稀疏向量
print( embedding['sparse'].indices ) #tokenid
print( embedding['sparse'].data )    #weight
print( embedding['sparse'].indptr )  #tokenid起始位置


# 测试
from utils.bge_m3_util import generate_hybrid_embeddings
embedding = generate_hybrid_embeddings(docs)
print('='*100)
print(embedding)