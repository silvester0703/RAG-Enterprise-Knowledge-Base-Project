# 【执行混合检索】
import os, logging
from dotenv import load_dotenv
from utils.bge_m3_util import generate_hybrid_embeddings
from utils.milvus_util import get_milvus_client, create_hybrid_search_request, execute_hybrid_search_request
from utils.logging_util import setup_logging

# 初始化加载
load_dotenv()
setup_logging()

# 日志记录对象
logger = logging.getLogger(__file__)


# 主方法(问题，文件标题列表)
def process(query:str, file_titles:list[str]=None):

    # 1、构建向量查询
    query_vector = generate_hybrid_embeddings([query])
    logger.info(f"1-构建向量查询语句")

    # 2、构建标量查询表达式：生成一个in语法
    filter_expr = None
    if file_titles is not None:
        file_title_str = ','.join(f'"{f}"' for f in file_titles) # "","",""
        filter_expr = f"file_title in [{file_title_str}]"        # file_title in ["","",""]
    logger.info(f"2-构建标量查询表达式：{filter_expr}")

    # 3、创建混合检索-请求对象
    requests = create_hybrid_search_request(
        dense_vector= query_vector['dense'][0],
        sparse_vector= query_vector['sparse'][0],
        expr= filter_expr,
        limit= int(os.getenv("SEARCH_LIMIT")) #注意：转一下整数
    )
    logger.info(f"3-创建多路检索的请求对象")

    # 4、执行检索
    client = get_milvus_client()
    results = execute_hybrid_search_request(
        client= client,
        collection_name= os.getenv("MILVUS_COLLECTION_NAME"),
        requests= requests,
        ranker_weight= (0.5, 0.5),
        output_fields= ["chunk_id", "title", "file_title", "content"],
        limit= int(os.getenv("HYBRID_SEARCH_LIMIT")) #需要整数，必须转一下
    )
    logger.info(f"4-执行混合检索：{results}")

    # 5、返回
    chunks = results[0] if results else []
    return { "embedding_chunks": chunks }



# 运行
if __name__=="__main__":
    # 默认当查询语句是正确的，对的
    print( process("中国科学院国家天文台是什么单位？") )

    # 这个就不对了
    # -没有明确到底是什么【它】
    # -正式检索，和部门有挂的都出来，不管是不是这个指定的
    # -【指代消解】：
    # 把 它，变成：中国科学院国家天文台
    # ==> 那么中国科学院国家天文台内部有哪些部门？
    # print( process("那么它内部有哪些部门？") )
