
## RAG阶段总结
整体流程分三个阶段：
1、离线入库：解析-》清洗-》图片理解-》切块-》向量化-》入库
2、在线问答：重写-》检索-》融合和重排-》生成-》SSE服务
3、效果评估：RAGAS

### 一、文档解析与预处理
    1、简单文档处理：01-doc_loader.ipynb
        TextLoader
        UnstructuredMarkdownLoader、PyPDFLoader
        UnstructuredWordDocumentLoader
        WebBaseLoader
    2、复杂文档处理：02-mineru_subprocess
        subprocess.Popen打开一个子进程启动mineru命令
        mineru3-->mineru4
    3、03_image_hander.py、04_image_upload:
        3.1、调用VLM模型进行图片理解
        3.2、图片存储:MINIO
### 二、切分与向量化
    1、递归切分： RecursiveCharacterTextSplitter，chunk_size|chunk_overlap
    2、标题切块：MarkdownHeaderTextSplitter
    语义切块：宏观切分（标题切块）+微观切分（递归切分）
    具体切块流程分四层：
        1、标题切分
        2、将表格独立处理、正文递归切分
        3、贪心打包
        4、优化：太小的块进行同章节合并
        5、表格的线性化
    3、向量化
       稠密向量：语义层面
       稀疏向量：关键词层面（CSR矩阵-》{token_id:weight}）|BGE-M3模型|BM25
### 三、生成与服务化
    1、构建回答Prompt:参考的上下文+历史记录+重写后的问题
    2、FastAPI构建回复接口：通过SSE两阶段来完成的
        2.1 SSE阶段一：/query接口-》通过后台任务启动线程执行RAG检索，并返回session_id
        2.2 SSE阶段二：/stream/{session_id}-》通过session_id获取RAG检索结果，并返回给前端

    