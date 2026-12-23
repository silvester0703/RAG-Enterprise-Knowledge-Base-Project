"""
前提：
    01~09：属于离线操作。本地资源入库

当前项目：
    把10,11,12三个知识点功能，再 + FastAPI + SSE，完成一个在线的RAG检索应用

为了应用规范一点：
    10,11,12三个课件重新定义为没有数字开头的脚本文件，提供这里使用
    同时，utils工具中，会追加SSE通讯

"""
########################################################################

import os, time, logging
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from starlette.background import BackgroundTasks #后台任务
from starlette.responses import FileResponse, StreamingResponse #响应
from starlette.staticfiles import StaticFiles #静态文件
import rewritten_query, shearch_embedding, response
from utils.logging_util import setup_logging

# 针对具体的模块文件，导入需要的对象
# -不能有重名，直接使用
from utils.sse_util import SSEEvent, sse_generator, create_sse_queue,push_to_session

# 针对目录，导入具体的模块文件
# -基于模块进行.调用
from utils import history_util


# 日志
setup_logging()
logger = logging.getLogger(__file__)


# 常量：当前项目根目录的绝对路径
ROOT = os.path.abspath( os.path.dirname(__file__) )
# 常量：页面文件的具体路径
FRONT_PAGE_DIR = os.path.join(ROOT, 'front')



# 格式约束
class QueryRequest(BaseModel):
    is_stream:bool = Field(True, description="是否流式返回")
    query:str = Field(..., description="用户问题")
    session_id:str = Field(..., description="会话ID")


# 核心：RAG检索 ======================================================================
def run_rag(session_id:str, question:str, is_stream:bool):
    try:

        # 1、消息过滤，指代替换
        # -先将消息添加到队列中
        push_to_session( session_id, SSEEvent.PROGRESS,
            {"done_list":[], "running_list":["问题重写"], "status":"processing"}  #自定义的
        )
        # -获取聊天历史
        before_history = history_util.get_history(session_id)
        # -问题处理-指代替换
        rq = rewritten_query.process(query=question, history=before_history)
        # -历史列表中新增用户消息
        history_util.add_user_message(session_id, question, rq)


        # 2、混合检索
        # -先将消息添加到队列中
        push_to_session( session_id, SSEEvent.PROGRESS,
            {"done_list":["问题重写"], "running_list":["混合检索"], "status":"processing"}  #执行过程 
        )
        # -向量检索，提供重写问题
        result = shearch_embedding.process(rq)
        # -提取结果
        docs = result.get("embedding_chunks", [])


        # 3、生成答案
        # -先将消息添加到队列中
        push_to_session( session_id, SSEEvent.PROGRESS,
            {"done_list":["问题重写","混合检索"], "running_list":["模型回复"], "status":"processing"}  #执行过程 
        )
        # -获取答复结果:【★★★★★ response.py中，有代码改动，★★★★★】
        # -方法会自动判断去的，那边会按照is_stream决定调用stream还是invoke
        answer = response.process(session_id, rq, before_history, docs, is_stream)
        # -历史列表中新增AI消息
        history_util.add_assistant_message(session_id, answer)


        # 4、RAG完成
        # -先将消息添加到队列中
        push_to_session( session_id, SSEEvent.PROGRESS,
            {"done_list":["问题重写","混合检索","模型回复"], "running_list":[], "status":"completed"}  #执行过程 
        )
        # -结束流推送
        if is_stream:
            push_to_session(session_id, SSEEvent.FINAL, {"answer":answer, "status":"completed"})
            push_to_session(session_id, SSEEvent.CLOSE, {})

        # 5、最终
        return {"answer":answer, "rewritten_query":rq}

    except Exception as ex:
        push_to_session(session_id, SSEEvent.ERROR, {"error":str(ex)})
        push_to_session(session_id, SSEEvent.CLOSE, {})
        return {"answer":"抱歉，RAG检索过程故障！", "error":str(ex)}
    

# 注册所有路由接口 ====================================================================
def _register_routes(app:FastAPI):

    # 主页-提供页面
    @app.get("/")
    async def index():
        #返回页面
        return FileResponse( os.path.join(FRONT_PAGE_DIR, "chat.html") )


    # 接口：问题
    @app.post("/query")
    async def query(request:QueryRequest, background_tasks:BackgroundTasks):
        # 提取参数
        is_stream = request.is_stream
        session_id = request.session_id
        question = request.query
        # 启动RAG检索
        if request.is_stream:
            # 流式输出：创建队列
            create_sse_queue(session_id)
            # 启动后台任务：启动一个独立的线程(多线程)没来执行RAG过程
            # -run_rag方法会自己去处理，检索，处理，加入列队
            background_tasks.add_task( run_rag,  session_id, question, is_stream)
            # 返回：客户端浏览器可以获取到，然后它会通过这里的参数再去调用另一个接口，要结果
            return {
                "task_id":session_id, 
                "session_id":session_id
            }
        else:
            # 非流式：直接返回结果
            result = run_rag(session_id, question, is_stream)
            # 返回：直接返回结果给客户端浏览器，js脚本自动处理显示
            return {
                "session_id": session_id,
                "answer": result.get("answer", ""),
                "error": None
            }


    # 接口：流式回发
    @app.get("/stream/{session_id}")
    async def stream(session_id:str, request:Request):
        # 流式返回
        return StreamingResponse(
            sse_generator(session_id, request),  #方法会从队列中提取推送
            media_type="text/event-stream"       #必须这个，SSE
        )


    @app.get("/history/{session_id}")
    async def history(session_id: str, limit: int = 50):
        records = history_util.get_history(session_id)
        items = [
            {
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("content", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "ts": r.get("ts"),
            }
            for r in records[-limit:]
        ]
        return {"session_id": session_id, "items": items}

    @app.delete("/history/{session_id}")
    async def clear_chat_history(session_id: str):
        count = history_util.clear_history(session_id)
        return {"deleted_count": count}


# 创建FastAPI应用 =====================================================================
def create_app() -> FastAPI:

    # 实例
    app = FastAPI()

    # 挂载：静态资源目录-网页
    app.mount("/front", StaticFiles(directory=FRONT_PAGE_DIR), name="front")

    # 调用方法：注册接口
    _register_routes(app)

    # 返回
    return app


#=====================================================================================


# 测试运行
if __name__=="__main__":
    # 按需导入：
    import uvicorn
    # 运行：代码的运行
    app = create_app()
    # 运行：启动服务器，执行指定文件:指定方法
    uvicorn.run("app:create_app", host="0.0.0.0", port=8000, reload=True)