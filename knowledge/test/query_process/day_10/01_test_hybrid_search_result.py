import json
import re
from json import JSONDecodeError
from typing import List, Dict, Any
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query

milvus_client = StorageClients.get_milvus_client()
search_requests: List[Dict[str, Any]] = create_hybrid_search_requests(dense_vector, sparse_vector)
hybrid_search_result = execute_hybrid_search_query(
    milvus_client=milvus_client,
    collection_name="products",
    search_requests=search_requests,
    ranker_weights=(0.5, 0.5),
    norm_score=True,
    limit=5,
    output_fields=["item_name"]  # 只查询kb_item_names_v1集合中item_name字段
)
print("类型：", type(hybrid_search_result))
print("外层长度：", len(hybrid_search_result))


if hybrid_search_result:
    print("第一个查询命中数：", len(hybrid_search_result[0]))
    if hybrid_search_result[0]:
        # 只打印第一条，避免刷屏
        print("第一条命中：", json.dumps(hybrid_search_result[0][0], indent=2, ensure_ascii=False))