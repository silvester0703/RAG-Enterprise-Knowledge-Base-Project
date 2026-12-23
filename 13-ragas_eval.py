from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRelevance # 上下文的相关性指标
from ragas.metrics.collections import AnswerRelevancy # 回答的相关性指标
from ragas.metrics.collections import ResponseGroundedness # 回答的忠诚度
from ragas.metrics.collections import Faithfulness # 回答的忠诚度
import os
from dotenv import load_dotenv
import asyncio
from ragas.embeddings.base import embedding_factory
load_dotenv()
# Setup LLM
client = AsyncOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)
llm = llm_factory("qwen3.8-flash", client=client)
embeddings = embedding_factory("openai", model="text-embedding-3-small", client=client)
# Create metric
#scorer = ContextRelevance(llm=llm)
#scorer = AnswerRelevancy(llm=llm, embeddings=embeddings)
#scorer = ResponseGroundedness(llm=llm) #nvidia轻量级的指标
scorer = Faithfulness(llm=llm) # 回答的忠诚度，ragas经典指标

async def rag_evaluate():
    # 1。计算上下文相关性指标：ContextRelevance
    # result = await scorer.ascore(
    #     user_input="张三什么时候在哪出生的？",
    #     retrieved_contexts=[
    #         #"张三，男，出生于1990年，毕业于北京大学。",
    #         #"张三，出生在山东淄博。"
    #         "张三，计算机专业，从事互联网开发，目前在腾讯工作"
    #     ]
    # )

    # # 2。回复的相关性指标：AnswerRelevancy
    # result = await scorer.ascore(
    #     user_input="张三什么时候在哪出生的？",
    #     #response="张三，男，出生于1990年，在上海出生，毕业于北京大学。", #0.8167842048604941
    #     response="张三今天大学毕业，主要从事互联网开发工作，目前还没成家，个人非常喜欢旅行，1990年的。" #：0.7556614829617585
    # )

    # # 3。回复的忠诚度：ResponseGroundedness
    # result = await scorer.ascore(
    #     response="张三1990年，在山东淄博出生！",
    #     retrieved_contexts=[
    #         "张三，男，出生于1990年，毕业于北京大学。",
    #         "张三，出生在山东淄博。",
    #     ],
    # )

    # 4。回复的忠诚度：Faithfulness
    result = await scorer.ascore(
        user_input="张三什么时候在什么地方出生的？",
        response="张三1990年，在山东淄博出生！",
        retrieved_contexts=[
            "张三，男，出生于1990年，毕业于北京大学。",
            "张三，出生在山东淄博。",
        ],
    )

    print(f"回复的忠诚度指标为：{result.value}") #回复的相关性指标为：0.8167842048604941

if __name__ == "__main__":
    asyncio.run(rag_evaluate())