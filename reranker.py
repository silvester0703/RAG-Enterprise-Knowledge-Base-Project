# 对块使用reranker模型进行重排序
import os
from dotenv import load_dotenv
from utils.bge_reranker_util import  get_reranker_model
load_dotenv()

reranker_max_top = int(os.getenv("RERANKER_MAX_TOP"))
reranker_min_top = int(os.getenv("RERANKER_MIN_TOP"))
reranker_gap_abs = float(os.getenv("RERANKER_GAP_ABS"))
reranker_gap_rel = float(os.getenv("RERANKER_GAP_REL"))

def _reranker(query, chunks):
    """
    使用reranker模型进行评分
    """
    reranker_model = get_reranker_model()
    pairs = [[query, chunk.get("content","")]for chunk in chunks]
    scores = reranker_model.compute_score(pairs) #只返回分数

    # 根据计算的得分进行降序排列
    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = scores[i] #给每个块添加一个平方属性

    # 根据rerank_score进行排序
    sorted_chunks = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return sorted_chunks

def _cliff_cutoff(sorted_chunks):
    """
    通过断崖算法确定要返回块的个数
    [{'chunk_id': '', 'title': '', 'content': '，。', 'rerank_score': 6.090847492218018},
    {'chunk_id': '', 'title': '', 'content': '', 'rerank_score': 0.2906109094619751},
    {'chunk_id': '', 'title': '', 'content': '。', 'rerank_score': -3.339672565460205},
    {'chunk_id': '', 'title': '', 'content': '。', 'rerank_score': -10.193259239196777}]
    """
    # 需要考虑一下边界问题：不要太少也不要太多
    min_top = min(reranker_min_top, len(sorted_chunks))
    max_top = min(reranker_max_top, len(sorted_chunks))

    top_k = max_top
    for i in range(min_top-1, max_top-1):
        s1 = sorted_chunks[i]["rerank_score"]
        s2 = sorted_chunks[i+1]["rerank_score"]
        if s1 is None or s2 is None:
            continue

        gap = abs(s1 - s2)
        rel = gap / (abs(s1) + 1e-6)

        if gap >=reranker_gap_abs or rel >=reranker_gap_rel:
            top_k = i+1
            print(f"断崖位置：{top_k}")
            break
    return sorted_chunks[:top_k]

def process(query, chunks):
    """
    使用reranker模型根据query计算每个chunks的相关性得分
    """
    # 1。使用reranker模型进行评分
    sorted_chunks = _reranker(query, chunks)
    #print(sorted_chunks)

    # 2。通过断崖算法返回评分结果
    top_chunks =_cliff_cutoff(sorted_chunks)

    return {"reranked_chunks": top_chunks}

if __name__ == "__main__":
    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {
                "chunk_id": "local_1",
                "title": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，"
                           "可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "title": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
            {
                "chunk_id": "local_3",
                "title": "主板保养技巧",
                "content": "主板保养需要定期清洁灰尘，这样可以减少短路问题"
            },
            {
                "chunk_id": "local_4",
                "title": "中国科学院天文台",
                "content": "中国科学院天文台是国家主办单位。"
            },
            {
                "chunk_id": "local_5",
                "title": "主板保养技巧",
                "content": "主要电源不亮说明存在短路！"
            },

            {
                "chunk_id": "local_6",
                "title": "主板保养技巧",
                "content": "短路是主板常见的问题，要注意观察。"
            },
            {
                "chunk_id": "local_7",
                "title": "主板保养技巧",
                "content": "主板短路通常表现为通电后风扇转一下就停。"
            },
        ]
    }

    result = process(mock_state["rewritten_query"], mock_state["rrf_chunks"])
    print(result)