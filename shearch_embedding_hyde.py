# 【执行混合检索】 + HYDE:先根据用户的问题生成一个假设性的答案，然后和原始问题进行拼接，再做向量化进行相似度检索

import os, logging
from dotenv import load_dotenv
from utils.bge_m3_util import generate_hybrid_embeddings
from utils.milvus_util import get_milvus_client, create_hybrid_search_request, execute_hybrid_search_request
from utils.logging_util import setup_logging
from utils.llm_util import get_llm_client

# 初始化加载
load_dotenv()
setup_logging()

# 日志记录对象
logger = logging.getLogger(__file__)

HYDE_PROMPT_TEMPLATE = """请基于以下用户查询生成一个简洁的回答范文。
用户查询: {query}
要求：
1. 回答要简洁明了，包含核心信息即可
2. 假设你是该领域的专家，提供专业的解释
3. 不要使用"假设"、"可能"等不确定的词汇
4. 保持回答与查询主题高度相关
5. 使用中文回答且不超过300字"""

def _generate_hyde_doc(query:str):
    llm = get_llm_client()
    prompt = HYDE_PROMPT_TEMPLATE.format(query=query)
    result = llm.invoke(prompt)
    return result.content

# 主方法(问题，文件标题列表)
def process(query:str, file_titles:list[str]=None):

    # 0。根据query构建一个假设性的答案
    answer = _generate_hyde_doc(query)
    logger.info(f"0-根据query构建一个假设性的答案：{answer}")

    combined_query  = f"{query} {answer}"
    # 1、构建向量查询
    query_vector = generate_hybrid_embeddings([combined_query])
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


if __name__ == "__main__":
    query = "中国科学院国家天文台是什么单位？"
    result = process(query)
    print(result)