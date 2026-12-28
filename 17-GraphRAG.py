# 基于llamaindex构建一个GraphRAG
# pip install llama-index-core>=0.10.0 llama-index-llms-openai-like llama-index-embeddings-dashscope llama-index-readers-file
from llama_index.embeddings.dashscope import DashScopeEmbedding
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
from openai import AsyncOpenAI
from llama_index.core import (
    SimpleDirectoryReader,
    PropertyGraphIndex,
    Settings,
)
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
import os
from llama_index.llms.openai_like import OpenAILike

api_key = os.getenv("DASHSCOPE_API_KEY")
api_base = os.getenv("DASHSCOPE_BASE_URL")
if not api_key:
    raise ValueError("请在 .env 文件中设置 DASHSCOPE_API_KEY")

# ── 1. 模型配置 ─────────────────────────────────────
# 关键修改：把 OpenAI 换成 OpenAILike，并显式指定 context_window
Settings.llm = OpenAILike(
    model="qwen3.8-flash",
    api_key=api_key,
    api_base=api_base,
    is_chat_model=True,
    context_window=128000,
)

Settings.embed_model = DashScopeEmbedding(
    model_name="text-embedding-v4",
    api_key=api_key,
    api_base=api_base,
)

# ── 2. 加载文档 ─────────────────────────────────────
documents = SimpleDirectoryReader("./data").load_data()
print(f"加载了 {len(documents)} 篇文档")

# ── 3. 建图 ─────────────────────────────────────────
index = PropertyGraphIndex.from_documents(
    documents,
    kg_extractors=[
        SimpleLLMPathExtractor(
            llm=Settings.llm,
            max_paths_per_chunk=10,   # 每个块最多抽 10 条三元组 （节点，关系，节点）
            num_workers=4,            # 并发，抽得快一点
        )
    ],
    show_progress=True,
)

# ── 4. 看看抽出了什么图（这一步别跳过！）──────────────
# ⚠️ 关键点：graph.nodes 里混着两种节点，别统一当实体处理
#    EntityNode —— 实体，有 .name / .label
#    ChunkNode  —— 原文块，只有 .text，【没有 .name】
from llama_index.core.graph_stores.types import EntityNode, ChunkNode

graph = index.property_graph_store.graph
entities = [n for n in graph.nodes.values() if isinstance(n, EntityNode)]
chunks = [n for n in graph.nodes.values() if isinstance(n, ChunkNode)]

print(f"\n节点总数: {len(graph.nodes)}  （实体 {len(entities)} + 原文块 {len(chunks)}）")
print(f"关系数: {len(graph.relations)}")

print("\n── 前 15 个实体 ──")
for node in entities[:15]:
    print(f"  [{node.label}] {node.name}")

print("\n── 前 15 条关系 ──")
for rel in list(graph.relations.values())[:15]:
    src = graph.nodes.get(rel.source_id)
    tgt = graph.nodes.get(rel.target_id)
    # 用 getattr 兜底，ChunkNode 参与的边也能显示
    s = getattr(src, "name", None) or getattr(src, "text", "?")[:20]
    t = getattr(tgt, "name", None) or getattr(tgt, "text", "?")[:20]
    print(f"  {s} --{rel.label}--> {t}")

# ── 5. 提问 ─────────────────────────────────────────
query_engine = index.as_query_engine(
    include_text=True,      # 把命中路径对应的原文块也带上（可溯源）
    similarity_top_k=3,
)

questions = [
    "张伟是谁？他和哪些组织有关？",                 # 单跳 + 局部
    "星跃科技收购芯动微电子后，芯片由谁代工？",      # 多跳：星跃→芯动→台积电
    "这份资料里涉及哪些公司，它们之间是什么关系？",   # 偏全局
]

for q in questions:
    print(f"\n{'='*60}\nQ: {q}\n{'='*60}")
    resp = query_engine.query(q)
    print(resp)