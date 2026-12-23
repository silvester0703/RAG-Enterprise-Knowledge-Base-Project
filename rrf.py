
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
    # TODO: 使用RRF算法进行多路融合

    # 3。返回所有融合后的块
    return None

if __name__ == "__main__":
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#3"}},
        ]
    }

    result = process(mock_state["embedding_chunks"], mock_state["hyde_embedding_chunks"])
    print(result)