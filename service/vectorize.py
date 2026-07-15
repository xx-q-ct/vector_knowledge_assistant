#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
向量化入库 + AI 总结
功能：
1. 读取 ai_text_output/*.txt 和 metadata_output/*.json
2. 用 BGE-M3 生成向量，存入 Milvus
3. 搜索时自动调用大模型进行智能总结
"""

import os
import sys
import time
import json
import glob as glob_module
import hashlib
import shutil
from pathlib import Path
from typing import Optional, Union

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.logger import logger

try:
    from sentence_transformers import SentenceTransformer
    from pymilvus import MilvusClient, DataType
    from pymilvus.milvus_client import IndexParams
except ImportError as e:
    raise ImportError(f"缺少依赖: {e}. 请安装: pip install pymilvus sentence-transformers")

_requests_available = True
try:
    import requests
except ImportError:
    _requests_available = False
    logger.warning("requests 未安装，AI 总结功能不可用")

_httpx_available = True
try:
    import httpx
except ImportError:
    _httpx_available = False
    logger.warning("httpx 未安装，流式总结功能不可用，请: pip install httpx")

try:
    from dotenv import load_dotenv
except ImportError:
    logger.warning("python-dotenv 未安装，请安装: pip install python-dotenv")
    load_dotenv = lambda: None


class Vectorizer:
    """向量化入库 + AI 总结"""

    # 类级别共享，避免每次请求重新加载模型
    _embedder = None
    _client = None
    _collection_loaded = False

    def __init__(
        self,
        txt_folder: str = "./ai_text_output",
        metadata_folder: str = "./metadata_output",
        milvus_uri: str = "./milvus_purchase_history.db",
        collection_name: str = "purchase_records",
        embedding_model: str = "BAAI/bge-m3",
        batch_size: int = 10,
        max_workers: int = 2,
    ) -> None:
        self.txt_folder = Path(txt_folder)
        self.metadata_folder = Path(metadata_folder)
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.max_workers = max_workers

        # 从 .env 读取大模型配置
        load_dotenv()
        self.api_url = (os.getenv("BASE_URL", "")).rstrip("/") + "/api/chat"
        self.model_name = os.getenv("MODEL_NAME", "")

        if not self.api_url.startswith("http") or not self.model_name:
            if not _requests_available:
                logger.warning("requests 未安装，AI 总结功能不可用")
            else:
                logger.warning("大模型 API 未完整配置，AI 总结功能不可用")
            self._llm_available = False
        else:
            self._llm_available = True
            logger.info(f"AI 总结已启用: {self.model_name} @ {self.api_url}")

    # ========================== 延迟加载 ================================

    def _load_embedder(self) -> "SentenceTransformer":
        if Vectorizer._embedder is None:
            logger.info("加载 embedding 模型...")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            start = time.time()
            Vectorizer._embedder = SentenceTransformer(
                self.embedding_model,
                local_files_only=True,
            )
            logger.info(f"加载完成 (耗时 {time.time() - start:.2f}s)")
        return Vectorizer._embedder

    def _init_client(self) -> "MilvusClient":
        if Vectorizer._client is None:
            Vectorizer._client = MilvusClient(self.milvus_uri)
        return Vectorizer._client

    def _ensure_collection_loaded(self) -> None:
        """确保集合已加载（只加载一次），加载失败抛出明确错误"""
        if Vectorizer._collection_loaded:
            return

        client = self._init_client()
        if not client.has_collection(self.collection_name):
            raise RuntimeError(
                f"集合 {self.collection_name} 不存在，请先运行 vectorize_and_store() 入库"
            )

        try:
            client.load_collection(self.collection_name)
            Vectorizer._collection_loaded = True
            logger.debug(f"集合 {self.collection_name} 已加载")
        except Exception as e:
            raise RuntimeError(
                f"加载集合 {self.collection_name} 失败: {e}\n"
                f"请检查 Milvus 数据库文件是否损坏"
            )

    def _load_metadata(self, source_name: str) -> dict:
        """根据文件名加载对应的元数据 JSON"""
        json_name = source_name.replace(".txt", ".json")
        json_path = self.metadata_folder / json_name

        if json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"加载元数据失败 {json_name}: {e}")
        return {}

    def _get_all_existing_sources(self) -> set[str]:
        """分页获取所有已存在的 source（避免 limit 截断）"""
        client = self._init_client()
        if not client.has_collection(self.collection_name):
            return set()

        # 确保集合已加载才能查询
        try:
            client.load_collection(self.collection_name)
        except Exception:
            pass

        existing = set()
        offset = 0
        limit = 1000
        
        while True:
            try:
                results = client.query(
                    collection_name=self.collection_name,
                    output_fields=["source"],
                    limit=limit,
                    offset=offset
                )
                if not results:
                    break
                for r in results:
                    if "source" in r:
                        existing.add(r["source"])
                offset += limit
                if len(results) < limit:
                    break
            except Exception as e:
                logger.warning(f"分页查询失败: {e}")
                break
        
        return existing

    # ========================== 入库 ================================

    def vectorize_and_store(self, file_names: list[str] | None = None) -> dict[str, int]:
        """读取 txt 和 json，生成向量并入库
        file_names: 可选，仅处理指定文件名的 .txt 文件
        """
        if not self.txt_folder.exists():
            logger.error(f"输入目录不存在: {self.txt_folder}")
            return {"total": 0, "success": 0, "new_added": 0}

        txt_files = list(self.txt_folder.glob("*.txt"))
        if file_names is not None:
            txt_files = [f for f in txt_files if f.name in file_names]
        if not txt_files:
            logger.warning(f"在 {self.txt_folder} 中没有找到 txt 文件")
            return {"total": 0, "success": 0, "new_added": 0}

        logger.info("=" * 60)
        logger.info("向量化入库开始 (含元数据)")
        logger.info(f"TXT 目录: {self.txt_folder}")
        logger.info(f"元数据目录: {self.metadata_folder}")
        logger.info(f"文件数量: {len(txt_files)}")
        logger.info("=" * 60)

        embedder = self._load_embedder()
        client = self._init_client()

        # 检查已有记录
        existing_sources = self._get_all_existing_sources()
        logger.info(f"已有 {len(existing_sources)} 条记录")

        # 准备数据
        texts = []
        sources = []
        metadatas = []

        for txt_file in txt_files:
            if txt_file.name in existing_sources:
                logger.info(f"跳过已入库: {txt_file.name}")
                continue

            try:
                text = txt_file.read_text(encoding='utf-8')
                if text.strip():
                    metadata = self._load_metadata(txt_file.name)
                    texts.append(text)
                    sources.append(txt_file.name)
                    metadatas.append(metadata)
            except Exception as e:
                logger.error(f"读取失败 {txt_file.name}: {e}")

        if not texts:
            stats = client.get_collection_stats(collection_name=self.collection_name)
            count = stats.get("row_count", 0)
            logger.info(f"所有文件已入库，共 {count} 条记录")
            return {"total": len(txt_files), "success": count, "new_added": 0}

        logger.info(f"新增 {len(texts)} 个文件待入库")

        # 检查集合是否存在，不存在则创建
        if not client.has_collection(self.collection_name):
            self._create_collection(client)

        # 生成向量并入库
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_sources = sources[i:i + self.batch_size]
            batch_metadatas = metadatas[i:i + self.batch_size]

            embeddings = embedder.encode(batch_texts).tolist()

            data = []
            for j, (text, source, metadata, embedding) in enumerate(
                zip(batch_texts, batch_sources, batch_metadatas, embeddings)
            ):
                # 从metadata中提取字段（兼容新旧字段）
                # 注意: dict.get(key, default) 在 key 存在但值为 None 时返回 None 而非 default
                # 所以需要用 "or" 兜底，确保 Milvus VARCHAR 字段不会收到 None
                doc_type = metadata.get("doc_type") or ""
                title = metadata.get("title") or ""
                date = metadata.get("date") or ""
                device_name = metadata.get("device_name") or ""
                amount = metadata.get("amount")
                amount_type = metadata.get("amount_type") or ""
                supplier = metadata.get("supplier") or ""
                buyer = metadata.get("buyer") or ""
                require = metadata.get("require") or ""
                
                #兼容旧字段名
                our_role = metadata.get("our_role", buyer if buyer else "")
                counterparty = metadata.get("counterparty", supplier if supplier else "")
                
                # 如果 amount 是字符串，尝试转数字
                if isinstance(amount, str):
                    try:
                        multiplier = 1.0
                        cleaned = amount.replace(",", "").strip()
                        if "万" in cleaned:
                            multiplier = 10000.0
                            cleaned = cleaned.replace("万", "")
                        if "亿" in cleaned:
                            multiplier = 100000000.0
                            cleaned = cleaned.replace("亿", "")
                        amount = float(cleaned) * multiplier
                    except (ValueError, TypeError):
                        logger.warning(f"金额转换失败: {amount}，将置为 0.0")
                        amount = 0.0

                # 确保 amount 不为 None（Milvus FLOAT 字段不接受 None）
                if amount is None:
                    amount = 0.0

                record = {
                    "text": text,
                    "source": source,
                    "vector": embedding,
                    "doc_type": doc_type,
                    "title": title,
                    "date": date,
                    "device_name": device_name,
                    "amount": amount,
                    "amount_type": amount_type,
                    "our_role": our_role,
                    "counterparty": counterparty,
                    "supplier": supplier,
                    "buyer": buyer,
                    "require": require,
                }
                data.append(record)

            client.insert(self.collection_name, data)
            logger.info(f"已入库 {min(i + self.batch_size, len(texts))}/{len(texts)}")

        #创建索引
        self._create_index(client)

        # 加载集合
        try:
            client.load_collection(self.collection_name)
            self._collection_loaded = True
            logger.info("集合已加载")
        except Exception as e:
            logger.warning(f"加载集合失败: {e}")

        stats = client.get_collection_stats(collection_name=self.collection_name)
        count = stats.get("row_count", 0)
        logger.info(f"入库完成，集合共有 {count} 条记录")
        return {"total": len(txt_files), "success": count, "new_added": len(texts)}

    def _create_collection(self, client: "MilvusClient") -> None:
        """创建集合（固定 schema）"""
        try:
            #先删除旧集合（如果存在）
            if client.has_collection(self.collection_name):
                client.drop_collection(self.collection_name)
            
            # 创建schema
            schema = client.create_schema(
                auto_id=True,
                enable_dynamic_field=False,
            )
            
            # 添加字段
            schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
            schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=255)
            schema.add_field(field_name="doc_type", datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=500)
            schema.add_field(field_name="date", datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name="device_name", datatype=DataType.VARCHAR, max_length=500)
            schema.add_field(field_name="amount", datatype=DataType.FLOAT)
            schema.add_field(field_name="amount_type", datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name="our_role", datatype=DataType.VARCHAR, max_length=255)
            schema.add_field(field_name="counterparty", datatype=DataType.VARCHAR, max_length=255)
            schema.add_field(field_name="supplier", datatype=DataType.VARCHAR, max_length=255)
            schema.add_field(field_name="buyer", datatype=DataType.VARCHAR, max_length=255)
            schema.add_field(field_name="require", datatype=DataType.VARCHAR, max_length=1000)

            client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
            )
            logger.info(f"已创建集合: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            raise

    def _create_index(self, client: "MilvusClient") -> None:
        """创建向量索引"""
        try:
            if not client.has_collection(self.collection_name):
                logger.warning(f"集合 {self.collection_name} 不存在，跳过索引创建")
                return

            # 检查索引是否已存在
            try:
                indexes = client.list_indexes(self.collection_name)
                if "vector" in indexes or "vector_idx" in indexes:
                    logger.info("索引已存在，跳过创建")
                    return
            except Exception:
                pass  # list_indexes 可能不支持，忽略 

            index_params = IndexParams()
            index_params.add_index(
                field_name="vector",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 128}
            )
            client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )
            logger.info("索引创建完成")
        except Exception as e:
            err_msg = str(e).lower()
            if "already exist" in err_msg or "duplicate" in err_msg:
                logger.info("索引已存在，跳过创建")
            else:
                logger.error(f"索引创建失败: {e}")

    # ========================== 关键词匹配 ================================

    @staticmethod
    def _keyword_match_score(query: str, record: dict) -> float:
        """计算查询词在记录各字段中的关键词命中分数（0.0~1.0）

        用于混合检索：与向量相似度加权融合，提升公司名等实体搜索的精确度。

        字段权重：
            supplier / buyer        → 1.0（公司名精确匹配）
            counterparty / our_role → 0.8
            device_name / title     → 0.6
            text                    → 0.3
        """
        if not query or not query.strip():
            return 0.0

        query_lower = query.lower().strip()
        # 查询词拆分为单字、双字、三字滑动窗口，兼顾精确匹配和部分匹配
        query_ngrams = set()
        for n in [1, 2, 3]:
            for i in range(len(query_lower) - n + 1):
                query_ngrams.add(query_lower[i:i + n])
        # 完整查询词权重最高
        query_ngrams.add(query_lower)

        def _field_score(field_value: str | None, weight: float) -> float:
            """计算单个字段的命中分数"""
            if not field_value:
                return 0.0
            field_lower = str(field_value).lower()
            # 完整匹配：查询词完整出现在字段中
            if query_lower in field_lower:
                return weight
            # 部分匹配：按 n-gram 命中比例
            hits = sum(1 for ng in query_ngrams if ng in field_lower)
            if hits > 0:
                return weight * (hits / max(len(query_ngrams), 1))
            return 0.0

        scores = []
        # 高权重字段：公司名
        scores.append(_field_score(record.get("supplier"), 1.0))
        scores.append(_field_score(record.get("buyer"), 1.0))
        # 中高权重
        scores.append(_field_score(record.get("counterparty"), 0.8))
        scores.append(_field_score(record.get("our_role"), 0.8))
        # 中权重：设备名、标题
        scores.append(_field_score(record.get("device_name"), 0.6))
        scores.append(_field_score(record.get("title"), 0.6))
        # 低权重：全文
        scores.append(_field_score(record.get("text"), 0.3))

        # 取最高分（不累加，因为多处出现同一关键词不代表更相关）
        return max(scores) if scores else 0.0

    # ========================== 检索 ================================

    def search(self, query: str, top_k: int = 3, filter_expr: Optional[str] = None,
               hybrid: bool = True, min_similarity: float = 0.25) -> list[dict]:
        """向量检索 + 元数据过滤 + 可选混合检索

        Args:
            query: 查询文本
            top_k: 返回结果数
            filter_expr: Milvus 标量过滤表达式
            hybrid: 是否启用混合检索（向量 + 关键词加权融合）
            min_similarity: 最低相似度阈值，低于此值的结果丢弃
        """
        embedder = self._load_embedder()
        client = self._init_client()

        # 检查集合是否存在
        if not client.has_collection(self.collection_name):
            logger.error(f"集合 {self.collection_name} 不存在，请先入库")
            return []

        # 确保集合已加载
        self._ensure_collection_loaded()

        # 混合检索时扩大召回范围，给关键词重排留空间
        fetch_k = top_k * 4 if hybrid else top_k
        # Milvus limit 上限 16384，避免溢出
        fetch_k = min(fetch_k, 100)

        query_embedding = embedder.encode([query]).tolist()

        results = client.search(
            collection_name=self.collection_name,
            data=query_embedding,
            limit=fetch_k,
            output_fields=[
                "source", "text",
                "doc_type", "title", "date",
                "device_name", "amount", "amount_type",
                "our_role", "counterparty", "supplier", "buyer", "require"
            ],
            filter=filter_expr
        )

        hits = []
        if results and results[0]:
            for hit in results[0]:
                entity = hit.get('entity', {})
                similarity = hit.get('distance', 0)

                record = {
                    "similarity": similarity,
                    "source": entity.get('source', ''),
                    "doc_type": entity.get('doc_type', ''),
                    "device_name": entity.get('device_name', ''),
                    "title": entity.get('title', ''),
                    "amount": entity.get('amount'),
                    "amount_type": entity.get('amount_type', ''),
                    "date": entity.get('date', ''),
                    "our_role": entity.get('our_role', ''),
                    "counterparty": entity.get('counterparty', ''),
                    "supplier": entity.get('supplier', ''),
                    "buyer": entity.get('buyer', ''),
                    "require": entity.get('require', ''),
                    "text": entity.get('text', ''),
                }

                if hybrid:
                    record["keyword_score"] = self._keyword_match_score(query, record)
                    # 加权融合：向量相似度 0.5 + 关键词匹配 0.5
                    record["final_score"] = 0.5 * similarity + 0.5 * record["keyword_score"]
                else:
                    record["keyword_score"] = 0.0
                    record["final_score"] = similarity

                hits.append(record)

        # 混合检索时按 final_score 重排
        if hybrid:
            hits.sort(key=lambda x: x["final_score"], reverse=True)

        # 在混合重排之后过滤，确保关键词匹配强但向量相似度偏低的结果不被误杀
        hits = [h for h in hits if h["final_score"] >= min_similarity]

        # 返回 top_k
        return hits[:top_k]

    def list_by_query(self, query: str, top_k: int = 50) -> list[dict]:
        """清单模式检索：扩大召回 + 关键词加权，不调用 LLM

        用于"搜公司名 → 列出所有产品"的场景。
        返回结果不截断，不做相似度过滤（关键词匹配主导排序）。
        """
        return self.search(
            query,
            top_k=top_k,
            hybrid=True,
            min_similarity=0.0,  # 不过滤，让关键词匹配主导
        )

    # ========================== AI 总结 ================================

    def _call_llm(self, prompt: str, max_retries: int = 3) -> str:
        """调用大模型 API"""
        if not self._llm_available:
            return "大模型 API 未配置"

        headers = {
            "Content-Type": "application/json"
        }

        data = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "你是一名专业的数据整理助手，根据检索到的采购、合同、技术要求等文档信息，生成清晰、准确的回答。不要编造不存在的信息。回答控制在 300 字以内，直击要点。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": float(os.getenv("LLM_TEMPERATURE", "0.3")),
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "1024")),
            "stream": False
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=data,
                    timeout=180
                )
                response.raise_for_status()
                result = response.json()
                # Ollama /api/chat 响应格式: {"message": {"content": "..."}, ...}
                return result["message"]["content"].strip()

            except requests.exceptions.Timeout:
                logger.warning(f"  请求超时 (尝试 {attempt + 1}/{max_retries})")
                wait = min(5 * (2 ** attempt), 60)
                time.sleep(wait)

            except requests.exceptions.RequestException as e:
                logger.warning(f"  请求失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                wait = min(3 * (2 ** attempt), 30)
                time.sleep(wait)

            except Exception as e:
                logger.error(f"  未知错误: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5 * (attempt + 1))
                else:
                    break

        return "总结生成失败，请稍后重试"

    async def _call_llm_stream(self, prompt: str, history: list[dict] | None = None):
        """流式调用 Ollama API，逐块 yield 文本

        Args:
            prompt: 当前用户问题（含检索上下文）
            history: 可选，之前的对话历史 [{"role": "user", "content": "..."}, ...]
        """
        if not self._llm_available or not _httpx_available:
            yield "大模型 API 未配置或 httpx 未安装"
            return

        headers = {
            "Content-Type": "application/json"
        }

        # 构建 messages：system + 历史对话 + 当前问题
        system_msg = {
            "role": "system",
            "content": (
                "你是一名专业的数据整理助手，根据检索到的采购、合同、技术要求等文档信息，"
                "生成清晰、准确的回答。不要编造不存在的信息。回答控制在 300 字以内，直击要点。"
                "如果用户使用了'刚才'、'上一个'、'那个'等指代词，请结合对话历史理解用户的意图。"
            )
        }
        messages = [system_msg]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        data = {
            "model": self.model_name,
            "messages": messages,
            "temperature": float(os.getenv("LLM_TEMPERATURE", "0.3")),
            "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "1024")),
            "stream": True
        }

        async with httpx.AsyncClient(timeout=180) as client:
            async with client.stream("POST", self.api_url, headers=headers, json=data) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        import json
                        obj = json.loads(line)
                        # 先提取 content（done 帧可能也携带最后一段文本）
                        content = obj.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if obj.get("done"):
                            break
                    except Exception:
                        continue

    async def search_and_summarize_stream(
        self, query: str, top_k: int | None = None, history: list[dict] | None = None
    ):
        """搜索 + 流式 AI 总结（异步生成器，逐字 yield）

        Args:
            query: 用户问题
            top_k: 检索返回数量
            history: 可选，之前的对话历史 [{"role": "user", "content": "..."}, ...]
        """
        if top_k is None:
            top_k = int(os.getenv("SEARCH_TOP_K", "4"))
        logger.info(f"搜索: {query}" + (f" (历史 {len(history)} 条)" if history else ""))

        # 向量检索
        results = self.search(query, top_k)

        if not results:
            yield "未找到相关结果。"
            return

        logger.info(f"找到 {len(results)} 条相关记录，开始流式总结...")

        # 构建 prompt
        prompt = self._build_summary_prompt(query, results)

        # 流式输出（传入对话历史）
        async for chunk in self._call_llm_stream(prompt, history=history):
            yield chunk

    def _build_summary_prompt(self, query: str, results: list[dict]) -> str:
        """构建总结 prompt（抽出来给同步和流式共用）"""
        result_texts = []
        for i, r in enumerate(results, 1):
            device = r.get('device_name', '未明确')
            date = r.get('date', '未明确')
            title = r.get('title', '未明确')
            amount = r.get('amount', '')
            amount_type = r.get('amount_type', '')
            supplier = r.get('supplier', r.get('counterparty', '未明确'))
            buyer = r.get('buyer', r.get('our_role', '未明确'))
            doc_type = r.get('doc_type', '未知')
            require = r.get('require', '')
            text = r.get('text', '')[:200]

            amount_str = f"{amount} 元" if amount else "未明确"
            if amount_type:
                amount_str = f"{amount_type} {amount_str}"

            result_texts.append(
                f"【{i}】{doc_type} | {title} | 设备:{device} | "
                f"供:{supplier} | 购:{buyer} | 金额:{amount_str} | 日期:{date} | "
                f"备注:{require if require else '无'}\n{text}"
            )

        combined = "\n---\n".join(result_texts)
        return f"""用户查询: "{query}"

检索到 {len(results)} 条相关记录，请基于以下信息直接回答。信息不完整时如实说明，不编造。

{combined}"""

    def summarize_results(self, query: str, results: list[dict]) -> str:
        """对检索结果进行 AI 总结"""
        if not results:
            return "未找到相关结果。"
        prompt = self._build_summary_prompt(query, results)
        return self._call_llm(prompt)

    def search_and_summarize(self, query: str, top_k: int | None = None) -> dict[str, Union[list[dict], str, int]]:
        """搜索 + AI 总结（纯数据返回，不打印到 stdout）"""
        if top_k is None:
            top_k = int(os.getenv("SEARCH_TOP_K", "4"))
        logger.info(f"搜索: {query}")

        results = self.search(query, top_k)

        if not results:
            return {"results": [], "summary": "未找到相关结果。", "total": 0}

        logger.info(f"找到 {len(results)} 条相关记录，正在生成总结...")

        # 生成 AI 总结
        summary = self.summarize_results(query, results)

        return {
            "results": results,
            "summary": summary,
            "total": len(results)
        }

    # ========================== 交互式 ================================

    def interactive(self) -> None:
        """交互式检索"""
        print("\n" + "=" * 60)
        print("智能检索系统")
        print("=" * 60)
        print(f"数据库: {self.milvus_uri}")
        print(f"集合: {self.collection_name}")
        print(f"AI 总结: {'已启用' if self._llm_available else '未启用'}")
        print("=" * 60)
        print("输入查询内容，输入 'exit' 退出")
        print("输入 'reindex' 重新入库")
        print("输入 'info' 查看数据库信息")
        print("=" * 60)

        while True:
            try:
                query = input("\n查询: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n退出")
                break

            if not query:
                continue

            if query.lower() == 'exit':
                print("退出")
                break

            if query.lower() == 'reindex':
                logger.info("重新入库...")
                self.vectorize_and_store()
                continue

            if query.lower() == 'info':
                self.show_info()
                continue

            # 执行搜索 + 总结
            result = self.search_and_summarize(query)

            print("\n" + "=" * 60)
            print("AI 总结")
            print("=" * 60)
            print(result["summary"])

            # 显示详细结果列表
            print("\n" + "=" * 60)
            print("📋 详细结果")
            print("=" * 60)
            for i, r in enumerate(result["results"], 1):
                print(f"\n{i}. {r['source']}")
                print(f"类型: {r['doc_type']}")
                print(f"设备: {r['device_name']}")
                amount_str = f"{r['amount']} 元" if r['amount'] else "未明确"
                if r.get('amount_type'):
                    amount_str = f"{r['amount_type']} {amount_str}"
                print(f"金额: {amount_str}")
                print(f"对方: {r['counterparty'] or r.get('supplier', '')}")
                print(f"日期: {r['date']}")
                print(f"相似度: {r['similarity']:.4f}")

    # ========================== 数据库信息 ================================

    def show_info(self) -> None:
        """显示数据库信息"""
        try:
            client = self._init_client()

            if client.has_collection(self.collection_name):
                stats = client.get_collection_stats(collection_name=self.collection_name)
                count = stats.get("row_count", 0)
                print("\n" + "=" * 60)
                print("数据库信息")
                print("=" * 60)
                print(f"集合名称: {self.collection_name}")
                print(f"文档数量: {count}")
                print(f"数据库文件: {os.path.abspath(self.milvus_uri)}")
                print("=" * 60)
            else:
                print("集合不存在，请先运行入库")
        except Exception as e:
            print(f"获取信息失败: {e}")

    def clear(self) -> None:
        """清理数据库（删除 Milvus 主文件及已知关联文件）"""
        # 仅删除已知的 Milvus Lite 文件，避免 glob 误删同名前缀文件
        patterns = [
            str(self.milvus_uri),                    # 主文件: milvus_xxx.db
            str(self.milvus_uri) + ".lock",          # 锁文件
            str(self.milvus_uri) + ".wal",           # WAL 日志
            str(self.milvus_uri) + "-journal",       # 回滚日志
            str(self.milvus_uri) + "/",              # 目录模式（Milvus Lite 可能创建目录）
        ]
        deleted = 0
        for pattern in patterns:
            for f in glob_module.glob(pattern):
                try:
                    if os.path.isdir(f):
                        shutil.rmtree(f)
                        logger.info(f"  已删除目录: {f}")
                    else:
                        os.remove(f)
                        logger.info(f"  已删除: {f}")
                    deleted += 1
                except OSError as e:
                    logger.error(f"  删除失败 {f}: {e}")

        if deleted == 0:
            logger.info(f"数据库不存在: {self.milvus_uri}")


# ========================== 命令行入口 ================================

def main() -> None:

    v = Vectorizer()

    if len(sys.argv) < 2:
        # 默认：交互模式
        # 检查是否需要先入库
        if not os.path.exists(v.milvus_uri):
            logger.info("数据库不存在，先执行入库...")
            v.vectorize_and_store()
        v.interactive()

    elif sys.argv[1] == "--index":
        v.vectorize_and_store()

    elif sys.argv[1] == "--search":
        query = sys.argv[2] if len(sys.argv) > 2 else input("请输入查询: ").strip()
        if query:
            result = v.search_and_summarize(query)
            print("\n" + "=" * 60)
            print("AI 总结")
            print("=" * 60)
            print(result["summary"])

    elif sys.argv[1] == "--info":
        v.show_info()

    elif sys.argv[1] == "--clear":
        v.clear()

    else:
        print("""
使用方法:
  python vectorize.py                 # 交互模式
  python vectorize.py --index         # 仅入库
  python vectorize.py --search "查询"  # 搜索 + AI 总结
  python vectorize.py --info          # 查看数据库信息
  python vectorize.py --clear         # 清理数据库
""")


if __name__ == "__main__":
    main()