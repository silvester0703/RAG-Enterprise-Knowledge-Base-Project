#【响应：完成模型回复】
# 1、原始问题                 ---起点：后面让应用的fastapi
# 2、问题重写，生成新问题      ---完成
# 3、进行混合检索，得到相关块  ---完成
# 4、模型答复                 ---现在↓

# 当前课件目录运行的步骤：
#  --->[11-问题重写]--->[10-检索]--->[12-现在]

import logging
from utils.llm_util import get_llm_client
from utils.logging_util import setup_logging

# 日志
setup_logging()
logger = logging.getLogger(__file__)


# 提示词模版
ANSWER_PROMPT = """你是一名智能助手，能根据参考内容回答用户问题。
要求：
1、尽量基于`参考内容`作答，不要编造不存在的事实
2、若用户的问题需要通过图片来辅助说明（例如：外观、结构、接线、示意图等），图片只能来自于本地切片文本中的图片，在答案最后，追加一个独立的图片区块。
【图片】
<图片url>
<图片url>
每行一个url，如果没有合适图片则不要输出图片区块

参考内容：
{context}

历史对话：
{history}

用户问题：
{question}

请回答：
"""

# 格式化切片数据
def _format_docs(docs, budget:int):
    # 目前已经有多长了
    used = 0
    # 行列表
    lines = []
    # 遍历
    for doc in docs:
        # 提取评分和内容
        score = doc.get('distance', 0)
        content = doc.get('entity', {}).get('content', "")
        # 合成字符串
        doc_str = f"[score={score:.3f}]\n{content}"
        # 判断长度
        if used + len(doc_str) > budget:
            break
        # 否则
        used += len(doc_str)
        lines.append(doc_str)
    # 返回
    return "\n\n".join(lines), budget-used




# 格式化历史记录
def _format_history(history, budget:int):
    # 目前已经有多长了
    used = 0
    # 行列表
    lines = []
    # 遍历
    for message in history:
        # 提取内容
        content = message.get('content', "")
        if not content:
            continue
        # 整理内容
        label = "用户" if message.get("role","")=="user" else "助手"
        line = f"{label}:{content}"
        # 判断长度
        used += len(line)
        if used > budget:
            break
        # 否则        
        lines.append(line)
    # 返回元组：内容，tokens
    return ("\n".join(lines), budget-used)


# 构建提示词
def _build_prompt(rewritten_query, history, docs):
    # 格式化列表数据，控制最终文本大小
    context_str = _format_docs(docs, 3000)
    history_str = _format_history(history, 2000)
    # 生成
    prompt = ANSWER_PROMPT.format(
        context= context_str or "无参考内容",
        history= history_str or "无参考内容",
        question= rewritten_query
    )
    # 返回
    print(prompt)
    return prompt



# 流式输出
def _stream_generate(prompt):
    try:
        # 获取模型客户端
        llm = get_llm_client()
        # 结果
        result = ""
        # 流式输出
        for chunk in llm.stream(prompt):
            # 数据获取：系统方法
            data = getattr(chunk, "content", "") or ""
            # 判断
            if data:
                # 累加记录内容
                result += data
                #TODO: 流式输出：得到的这个data立刻输出给客户端（这里暂时没开发）
    except Exception as ex:
        logger.error(f"流式输出出现错误：{str(ex)}")
    # 返回
    return result



# 非流式输出
def _invoke_generate(prompt):
    try:
        # 获取模型客户端
        llm = get_llm_client()
        result = llm.invoke(prompt)
        return result.content        
    except Exception as ex:
        logger.error(f"非流式输出出现错误：{str(ex)}")
        return f"系统回复出现问题：{str(ex)}"




# 主运行方法(重写问题，历史记录，相关块，是否流式输出)
def process(rewritten_query, history, docs, is_stream):

    # 生成提示词
    prompt = _build_prompt(rewritten_query, history, docs)

    # 答复
    if is_stream:
        # 流式
        answer = _stream_generate(prompt)
    else:
        # 非流式
        answer = _invoke_generate(prompt)

    # 返回
    return answer





# 测试
if __name__=="__main__":
    query = "中国科学院国家天文台是什么单位？"
    history = [
        {"role":"user", "content":query}
    ]
    docs = [
        {
            'chunk_id': 471287857815768026, 
            'distance': 0.6278619766235352, 
            'entity': {
                'content': '中国科学院国家天文台是中国科学院直属事业单位，成立于 2001 年 4 月，系由中国科学院天文领域原两台一所两站整合而成。  \n中国科学院国家天文台发展目标是：建设成为集天文学基础前沿研究、天文技术方法创新应用、地基与空间重大天文观测装置建造运行、国家月球与深空探测科学应用和空间碎片监测与应用等“四位一体”的、世界一流水平的综合性国家天文研究机构，', 
                'title': '（二）机构设置', 
                'file_title': 'sample.md', 
                'chunk_id': 471287857815768026
            }
        }, 
        {
            'chunk_id': 471287857815768025, 
            'distance': 0.6243425011634827, 
            'entity': {
                'content': '![中国科学院国家天文台标志](http://localhost:9000/knowledge-base/sample/d687474479907344ae9f0f93e9e839ea929c5ef1ed54d97dfc30db3fadf183c4.jpg)  \n中国科学院国家天文台  \nNATIONAL ASTRONOMICAL OBSERVATORIES, CAS\n\n![中国科学院国家天文台园区建筑景观](http://localhost:9000/knowledge-base/sample/b6271dbfdb5b3ae44bfe123cf3ec1a7564b46e2c7a432e24c1edb2a802ba1d90.jpg)', 
                'title': '目 录', 
                'file_title': 'sample.md', 
                'chunk_id': 471287857815768025
            }
        }
    ]
    print( process(query, history, docs, True) )
