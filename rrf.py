import os
from dotenv import  load_dotenv
load_dotenv()

def _extract_entity(chunks):
    out = []
    for doc in (chunks or []):
        if not doc or not doc.get("entity"):
            continue
        out.append(doc.get("entity") or doc)
    return out

def process(embedding_chunks, hyde_embedding_chunks):
    """通过RRF实现两路的融合"""
    # 1。获取每一路的块
    sources = {
        "embedding": (_extract_entity(embedding_chunks), 1.0), # 1.0表示该路的权重
        "hyde": (_extract_entity(hyde_embedding_chunks), 0.7)
    }
    #print(sources)
    # 2。使用RRF算法对每一路中的块计算评分
    source_weight = list(sources.values()) # [ (_extract_entity(embedding_chunks), 1.0),(_extract_entity(hyde_embedding_chunks), 0.7)]
    rrf_results = rrf(source_weight, int(os.getenv("RRF_K")), int(os.getenv("RRF_MAX_RESULTS"))) ## [(块1, 0.02768376520359598), (块2, 0.02760444209413009), (块3, 0.015873015873015872), (块4, 0.01111

    rrf_chunks = [chunk for chunk, _ in rrf_results]
    # 3。返回所有融合后的块
    return {"rrf_chunks": rrf_chunks}

def rrf(source_weight, k, max_result):
    """实现多路融合"""
    """
         [ 
            ([
                {"chunk_id": "chunk_1", "content": "向量搜索结果#1"},
                {"chunk_id": "chunk_2", "content": "向量搜索结果#2"},
                {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}
            ], 1.0), #第一路的内容
            
            ([
            {"chunk_id": "chunk_2", "content": "HyDE搜索结果#1"},
            {"chunk_id": "chunk_1", "content": "HyDE搜索结果#2"},
            {"chunk_id": "chunk_4", "content": "HyDE搜索结果#3"}
            ], 0.7) # 第二路的内容
        ]
    """
    chunk_map = {} # chunk_id-》块
    score_map = {} # chunk_id-》累计的评分
    for source, weight in source_weight:
        for rank, chunk in enumerate(source, start=1):
            chunk_id = chunk.get("chunk_id")
            score = weight / (k + rank)
            score_map[chunk_id] = score_map.get(chunk_id, 0) + score
            chunk_map[chunk_id] = chunk

    # 根据score_map进行排序并截断
    #return sorted([(chunk_map[chunk_id], score) for chunk_id, score in score_map.items()], key=lambda x: x[1], reverse=True)[:max_result]
    temp = [] #[(块1, 0.02768376520359598), (块2, 0.02760444209413009), (块3, 0.015873015873015872), (块4, 0.01111111111111111)]
    for chunk_id, score in score_map.items():
        temp.append((chunk_map[chunk_id], score))

    res = sorted(temp, key=lambda x: x[1], reverse=True)
    return res[:max_result] # [(块1, 0.02768376520359598), (块2, 0.02760444209413009), (块3, 0.015873015873015872), (块4, 0.01111111111111111)]

if __name__ == "__main__":
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
            {"entity": {"chunk_id": "chunk_4", "content": "向量搜索结果#4"}}
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#4"}},
        ]
    }

    result = process(mock_state["embedding_chunks"], mock_state["hyde_embedding_chunks"])
    print(result)
    """
    {'rrf_chunks': [
        {'chunk_id': 'chunk_1', 'content': 'HyDE搜索结果#1'}, 
        {'chunk_id': 'chunk_2', 'content': 'HyDE搜索结果#2'}, 
        {'chunk_id': 'chunk_4', 'content': 'HyDE搜索结果#4'}, 
        {'chunk_id': 'chunk_3', 'content': '向量搜索结果#3'}]}
    """