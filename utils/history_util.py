#【会话历史记录】
# -案例，暂不入库，内存上的

import time
from typing import Dict, List

# 全局变量: str就是会话id
_history: Dict[str, List[Dict]] = {}


# 获取指定会话的历史记录
def get_history(session_id:str) -> List[Dict]:
    # 调用方法：如果没有，返回空列表，但是这个对象还是会set创建的，session_id:[]
    return _history.setdefault(session_id, [])


# 追加用户的消息(会话id，原本消息内容，指代替换的消息内容)
def add_user_message(session_id:str, content:str, rewritten_query:str="") -> Dict:
    record = {
        "role": "user",
        "content": content,
        "rewritten_query": rewritten_query,
        "ts": time.time()
    }
    # 追加记录
    get_history(session_id).append(record)
    # 返回
    return record


# 追加模型的消息
def add_assistant_message(session_id:str, content:str) -> Dict:
    record = {
        "role": "assistant",
        "content": content,
        "rewritten_query": "",
        "ts": time.time()
    }
    # 追加记录
    get_history(session_id).append(record)
    # 返回
    return record


# 情况指定会话
def clear_history(session_id:str) -> int:
    size = len(_history.get(session_id, []))
    _history[session_id] = []
    return size












