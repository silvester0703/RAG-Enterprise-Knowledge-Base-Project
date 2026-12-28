#使用RAGAS框架对RAG进行评估：
# 1。先收集数据：用户的问题、上下文、模型的回复
# 2。计算指标：上下文的相关性指标、回答的相关性指标、回答的忠诚度、回答的忠实度
import asyncio
import os
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import ContextRelevance,AnswerRelevancy,ResponseGroundedness,Faithfulness # 回答的忠诚度

import reranker
import rrf
from utils import history_util
import rewritten_query
import shearch_embedding
import shearch_embedding_hyde
import response
import pandas as pd

retrieve_history = [] #记录需要评估的数据
client = AsyncOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)
llm = llm_factory("qwen3.8-flash", client=client)

#这里使用的embedding模型要和构建RAG使用的embedding模型一致
embeddings= embedding_factory("huggingface", model="./model/bge-m3", client=client)
#获取每个块中的content内容
def _extract_content(chunks):
    contents = []
    for chunk in chunks or []:
        if not isinstance(chunk, dict):
            continue
        entity = chunk.get("entity", chunk) or {}
        content = (entity.get("content", "") or "").strip()
        if content:
            contents.append(content)
    return  contents

def run_rag(question, session_id):
    try:
        # 1、消息过滤，指代替换
        # -获取聊天历史
        before_history = history_util.get_history(session_id)
        # -问题处理-指代替换
        rq = rewritten_query.process(query=question, history=before_history)
        # -历史列表中新增用户消息
        history_util.add_user_message(session_id, question, rq)

        # 2、混合检索
        # 第一路：向量检索，提供重写问题
        embedding_result = shearch_embedding.process(rq) #直接根据问题进行混合检索
        embedding_docs = embedding_result.get("embedding_chunks", [])

        # 第二路：HYDE
        hyde_result = shearch_embedding_hyde.process(rq) #混合检索+HYDE
        hyde_docs = hyde_result.get("embedding_chunks", [])

        # 使用RRF实现两路的融合
        rrf_result = rrf.process(embedding_docs,hyde_docs) #{"rrf_chunks": rrf_chunks}
        rrf_docs = rrf_result.get("rrf_chunks", [])

        # 对RRF融合后的块按照重排序模型重新排列每个块
        reranker_result = reranker.process(rq, rrf_docs) #{"reranked_chunks": top_chunks}
        docs = reranker_result.get("reranked_chunks", [])

        # 3、生成答案
        answer = response.process(session_id, rq, before_history, docs, False)
        # -历史列表中新增AI消息
        history_util.add_assistant_message(session_id, answer)

        # 4、RAG完成
        retrieve_history.append({
            "user_input":rq,
            "response":answer,
            "retrieved_contexts":_extract_content(docs),
        })
        return {"answer":answer, "rewritten_query":rq}

    except Exception as ex:
        return {"answer":"抱歉，RAG检索过程故障！", "error":str(ex)}

async def evaluate_rag(datas):
    metrics ={
        "context_relevance": ContextRelevance(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "response_groundedness": ResponseGroundedness(llm=llm),
        "faithfulness": Faithfulness(llm=llm)
    }
    rows = []
    for data in datas:
        # 1。计算上下文相关性指标
        # context_relevance = await metrics["context_relevance"].ascore(
        #     user_input=data["user_input"],
        #     retrieved_contexts=data["retrieved_contexts"],
        # )
        #
        # # 2。计算回复的相关性
        # answer_relevancy = await metrics["answer_relevancy"].ascore(
        #     user_input=data["user_input"],
        #     response=data["response"],
        # )
        #
        # # 3。计算上下文相关性指标
        # response_groundedness = await metrics["response_groundedness"].ascore(
        #     response=data["response"],
        #     retrieved_contexts=data["retrieved_contexts"],
        # )
        #
        # # 4。计算上下文相关性指标
        # faithfulness = await metrics["faithfulness"].ascore(
        #     user_input=data["user_input"],
        #     response=data["response"],
        #     retrieved_contexts=data["retrieved_contexts"],
        # )
        #
        # rows.append({
        #     "context_relevance":context_relevance.value,
        #     "answer_relevancy":answer_relevancy.value,
        #     "response_groundedness":response_groundedness.value,
        #     "faithfulness":faithfulness.value
        # })

        # 将上述同步过程变成异步执行
        results = await asyncio.gather(
            metrics["context_relevance"].ascore(
                user_input=data["user_input"],
                retrieved_contexts=data["retrieved_contexts"],
            ),
            metrics["answer_relevancy"].ascore(
                user_input=data["user_input"],
                response=data["response"],
            ),
            metrics["response_groundedness"].ascore(
                response=data["response"],
                retrieved_contexts=data["retrieved_contexts"],
            ),
            metrics["faithfulness"].ascore(
                user_input=data["user_input"],
                response=data["response"],
                retrieved_contexts=data["retrieved_contexts"],
            )
        )
        rows.append({
            "context_relevance":results[0].value,
            "answer_relevancy":results[1].value,
            "response_groundedness":results[2].value,
            "faithfulness":results[3].value,
        })

    return pd.DataFrame(rows)

async def main():
    # 1。设计测试案例，收集数据
    query_list = [
        "中国科学院国家天文台是什么类型的单位？",
        "它内部都有哪些部门？"
    ]

    for query in query_list:
        print(f"================={query}================")
        run_rag(query, session_id="1")  # 根据用户的问题运行检索过程

    # ############################
    # print("="*50)
    # print(retrieve_history)

    # 2。计算指标
    eval_result = await evaluate_rag(retrieve_history)

    # 3。显示指标
    # 输出评估结果的关键指标
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    print(
        eval_result[
            [
                "context_relevance",
                "answer_relevancy",
                "response_groundedness",
                "faithfulness",
            ]
        ]
    )

if __name__ == "__main__":
    asyncio.run(main())