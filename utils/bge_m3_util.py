#【BGE-M3模型的工具】
# 需要安装：pip install numpy

from typing import List
from pymilvus.model.hybrid import BGEM3EmbeddingFunction


# 模型对象
_bge_m3_model = None


# 获取模型对象
def get_bge_m3_embedding_model():
    global _bge_m3_model
    if _bge_m3_model is not None:
        return _bge_m3_model
    try:
        _bge_m3_model = BGEM3EmbeddingFunction(
            model_name="./model/bge-m3"
        )
    except Exception as ex:
        print("BGE-M3 模型加载失败：", repr(ex))
        return None
    return _bge_m3_model


# 文本生成向量
def generate_hybrid_embeddings(documents:List[str]):
    """
    把传入的文本生成向量
    最终返回是个字典：{稠密，稀疏}
    """
    try:
        # 1、生成嵌入
        # -模型
        model = get_bge_m3_embedding_model()
        # -生成
        embedding_result = model.encode_documents(documents)

        # 2、遍历每一个文档
        # -变量：针对稀疏
        processed_sparse_result = []

        # -结构csr矩阵：获取稀疏向量
        csr_array = embedding_result['sparse']
        ind_ptr = csr_array.indptr   #索引位置
        indices = csr_array.indices  #tokenid
        data = csr_array.data        #widget

        # -迭代
        for index in range( len(documents) ):
            # 获取行索引的起始值
            start_ind_ptr = ind_ptr[index]
            end_ind_ptr = ind_ptr[index+1]

            # 获取tokenid
            token_id = indices[start_ind_ptr:end_ind_ptr].tolist()

            # 获取权重
            weight = data[start_ind_ptr:end_ind_ptr].tolist()

            # 获取稀疏向量
            sparse_vector = dict( zip(token_id, weight) )
            processed_sparse_result.append(sparse_vector)

        # 返回
        return {
            "dense": [ den.tolist() for den in embedding_result['dense'] ],
            "sparse": processed_sparse_result
        }
    except:
        return None


    # 结果结构：
    # { "dense":[[],[],...],  "sparse":[{"token_id":"weight"},{"token_id":"weight"},...] }