from FlagEmbedding import FlagReranker

_reranker_model = None

def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = FlagReranker('./model/bge-reranker-base')
    return _reranker_model


if __name__ == "__main__":
    reranker_model = get_reranker_model()
    query = "中国科学院国家天文台是什么类型的单位？"
    chunks = [
        "中国科学院国家天文台新时期办台方针是：以“出重大成果、出优秀人才”为中心",
        "中国科学院国家天文台是中国科学院直属事业单位，成立于 2001 年 4 月，系由中国科学院天文领域原两台一所两站整合而成",
        "中国科学院国家天文台发展目标是：建设成为集天文学基础前沿研究、天文技术方法创新应用、地基与空间重大天文观测装置建造运行、国家月球与深空探测科学应用和空间碎片监测与应用等“四位一体”的、世界一流水平的综合性国家天文研究机构，引领中国天文事业实现新的跨越，为加快实现国家高水平科技自立自强做出应有贡献，为人类探索宇宙奥秘做出中国贡献。",
    ]
    paris = [[query, doc] for doc in chunks]
    scores = reranker_model.compute_score(paris)
    print(scores) # 得到每个块和问题之间相关性的得分！！

    # 按照得分从高到低向将进行排序
    temp=[]
    for chunk, score in zip(chunks, scores):
        temp.append((chunk, score))

    #print(temp)
    sorted_chunks = sorted(temp, key=lambda x: x[1], reverse=True)
    print(sorted_chunks)

    #LLM-as-a-Judge:兼顾评估能力和调用成本
    #qwen4-max(10)->qwen3.8-flash(0.8)->qwen3.7-plus(2)