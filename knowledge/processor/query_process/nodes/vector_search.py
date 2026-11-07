from typing import Tuple
import json

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import item_names_filter, create_hybrid_search_requests, execute_hybrid_search_query


class VectorSearchNode(BaseNode):
    name = "vector_search"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
            1.参数校验
            self.validate_query_inputs(state)
            2.获取依赖
            3.查询向量化
            4.构建过滤条件
            5.创建搜索请求
            6.执行混合检索
            return: {"embedding_chunks":[...}
        """

        # 1.参数校验
        #-> Tuple[str, list]
        validate_rewritten_query, validate_item_names = self.validate_query_inputs(state)

        # 2.获取依赖
        """目的： 获取嵌入模型和 Milvus 客户端单例。"""
        try:
            embedding_model = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f"Failed to get bge_m3_client: {e}")
            return {}

        #Milvus 客户端
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f"Failed to get milvus client: {e}")
            return {}

        try:
            # 3.查询向量化
            embedding_hybrid_result: dict[str,list] = generate_bge_m3_hybrid_vectors(embedding_model, validate_item_names, True)   #注意

            # 4.构建过滤条件
            expr, expr_params = item_names_filter(validate_item_names)

            # 5.创建混合搜索请求
            search_requests = create_hybrid_search_requests(
                        dense_vector=embedding_hybrid_result["dense"][0],
                        sparse_vector=embedding_hybrid_result["sparse"][0],
                        expr=expr,
                        expr_params=expr_params,
                        limit=5
            )

            # 6.执行混合检索
            hybrid_result = execute_hybrid_search_query(
                milvus_client=milvus_client,
                collection_name=self.config.chunks_collection,
                search_requests=search_requests,
                ranker_weights=(0.5,0.5),
                norm_score=True,
                limit=5,
                output_fields=["chunk_id", "item_name", "content", "title"]
            )
            # print(hybrid_result)
            # print("\n")
            # print("\n")
            # print("\n")

            # 7.回填结果
            return {
                "embedding_chunks": hybrid_result[0]
            }
        except Exception as e:
            self.logger.error(f"Failed to execute hybrid search: {e}")
            return {}


    def validate_query_inputs(self, state: QueryGraphState) -> Tuple[str, list]:
        #参数校验

        rewritten_query = state["rewritten_query"]
        item_names = state["item_names"]

        if not rewritten_query or not isinstance(rewritten_query, str):
            self.logger.error(f"rewritten_query is not valid: {rewritten_query}")
            raise StateFieldError("rewritten_query",self.name)

        if not item_names or not isinstance(item_names, list):
            self.logger.error(f"item_names is not valid: {item_names}")
            raise StateFieldError("item_names",self.name)

        return rewritten_query, item_names

if __name__ == '__main__':
    state = {
        "rewritten_query": "万用表如何测量电阻",
        "item_names": ["RS-12 数字万用表"]
    }

    vector_search = VectorSearchNode()
    result = vector_search(state)

    for r in result.get('embedding_chunks', []):
        print(json.dumps(r, ensure_ascii=False, indent=2))


        """{
  "chunk_id": 470098978848389171,
  "distance": 0.7451764345169067,
  "entity": {
    "chunk_id": 470098978848389171,
    "item_name": "RS-12 数字万用表",
    "content": "万用表RS-12的使用\n\n![RS-PRO品牌标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/d329d008ba12d6f5eed073b52a378a6829cb4c1baef85b0d77934fa902bbb7fd.jpg)\n\n使用说明书\n\nRS-12\n\n编号: 123-1939\n\n数字万用表\n\n![中文标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/81735c16d6175e1dd624407b3448d8bf2039d8e22b1f9cc3941e533706a070a9.jpg)\n\nCE\n\n![RS-12数字万用表正面结构与功能标识图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/f179d9399297a15b5d4e764602734c25302eec0b528b231f0e455ca9c76dce0b.jpg)\n",
    "title": "万用表RS-12的使用"
  }
}
{
  "chunk_id": 470098978848389174,
  "distance": 0.7277313470840454,
  "entity": {
    "chunk_id": 470098978848389174,
    "item_name": "RS-12 数字万用表",
    "content": "## 控制与端口\n\n\n1.LCD液晶显示\n\n2.功能选择转盘\n\n3.10A端口\n\n4.COM端口\n\n5.正极端口\n\n6.数据保持按键\n\n7.背光按键\n\n![万用表RS-12面板布局与主要部件标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/d6946861c4592804bd8d7e75b58029565712d4dc58f855e374bf0fcf370c91dd.jpg)\n",
    "title": "## 控制与端口"
  }
}
{
  "chunk_id": 470098978848389176,
  "distance": 0.7123097777366638,
  "entity": {
    "chunk_id": 470098978848389176,
    "item_name": "RS-12 数字万用表",
    "content": "## 规格\n\n- 【直流电压】(对应功能)：量程为200mV，分辨率为0.1mV，精确度为± (0.5% reading + 2 digits)。\n- 【直流电压】(对应功能)：量程为2000mV，分辨率为1mV，精确度为± (0.5% reading + 2 digits)。\n- 【直流电压】(对应功能)：量程为20V，分辨率为0.01V，精确度为± (0.5% reading + 2 digits)。\n- 【直流电压】(对应功能)：量程为200V，分辨率为0.1V，精确度为± (0.8% reading + 2 digits)。\n- 【直流电压】(对应功能)：量程为600V，分辨率为1V，精确度为± (0.8% reading + 2 digits)。\n- 【交流电压】(对应功能)：量程为200V，分辨率为0.1V，精确度为± (1.2% reading + 10 digits50/60Hz)。\n- 【交流电压】(对应功能)：量程为600V，分辨率为1V，精确度为± (1.2% reading + 10 digits50/60Hz)。\n- 【直流电流】(对应功能)：量程为2000μA，分辨率为1μA，精确度为± (1.0% reading + 2 digits)。\n- 【直流电流】(对应功能)：量程为20mA，分辨率为10μA，精确度为± (1.0% reading + 2 digits)。\n- 【直流电流】(对应功能)：量程为200mA，分辨率为100μA，精确度为± (1.2% reading + 2 digits)。\n- 【直流电流】(对应功能)：量程为10A，分辨率为10mA，精确度为± (2.0% reading + 2 digits)。\n- 【电阻】(对应功能)：量程为200Ω，分辨率为0.1Ω，精确度为± (0.8% reading + 2 digits)。\n- 【电阻】(对应功能)：量程为2000Ω，分辨率为1Ω，精确度为± (0.8% reading + 2 digits)。\n- 【电阻】(对应功能)：量程为20kΩ，分辨率为0.01kΩ，精确度为± (0.8% reading + 2 digits)。\n- 【电阻】(对应功能)：量程为200kΩ，分辨率为0.1kΩ，精确度为± (0.8% reading + 2 digits)。",
    "title": "## 规格"
  }
}
{
  "chunk_id": 470098978848389173,
  "distance": 0.41958120465278625,
  "entity": {
    "chunk_id": 470098978848389173,
    "item_name": "RS-12 数字万用表",
    "content": "## 安全标识\n\n\n![危险电压警告标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/6ed1c2d2c192fe7422f77d0eb13133a4f4b01ea3e738ce2017bc5df75185e1a0.jpg)\n\n表明此操作须参照说明书进行。\n\nWARNING 表明此处可能出现危险电压，请避开以免导致死亡或严重伤害。\n\nCAUTION 表明此处可能出现危险电压，请避开以免导致仪表的损坏。\n\n![最大输入电压标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/4033d9da04e1ffceb8382efdf1c281a8fbddf7ebe238b3aa131ff2f0c43fbeb0.jpg)\n\n请勿连接到500VAC或VDC的电路上。\n\n![高压危险警示符号](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/2219ca75130874ec766983013be86c7afd233a4a1b3a5188990261156f1f2cc5.jpg)\n\n表明此端口可能出现危险电压。\n\n![双绝缘保护标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/6b7cc68242e90cec872c128c48320467c4ea101b9973420a5a2a2c46c1a7d489.jpg)\n\n双绝缘保护。\n",
    "title": "## 安全标识"
  }
}
{
  "chunk_id": 470098978848389179,
  "distance": 0.41742902994155884,
  "entity": {
    "chunk_id": 470098978848389179,
    "item_name": "RS-12 数字万用表",
    "content": "## 电池安装\n\n\n警告: 为防触电, 打开电池后盖前后，请勿操作仪表并把表笔与电源断开。\n\n1. 把表笔与仪表断开。\n\n2. 用螺丝刀拧开电池后盖上的螺母。\n\n3. 正确安装电池，正负极应一致。\n\n4. 盖上电池后盖并拧紧螺丝钉。\n\n警告: 为防触电,在电池后盖安装和固定之前，请勿操作仪表。\n\n注意: 若仪表出现工作不正常，请检测保险丝和电池是否完好以及是否放在正确的位置。\n",
    "title": "## 电池安装"
  }
}"""