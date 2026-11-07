from typing import Tuple

from langchain_core.messages import SystemMessage, HumanMessage

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompt.query_prompt import HYDE_USER_PROMPT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import item_names_filter, create_hybrid_search_requests, execute_hybrid_search_query


class HyDeSearchNode(BaseNode):
    name = "hyde_search"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """实现一个能够：
                1. 使用 LLM 生成与用户问题相关的假设性答案文档
                2. 将原问题与假设文档拼接，形成增强查询
                3. 对增强查询执行混合向量检索
                4. 返回语义匹配度更高的文档切片

            1.参数校验
            2.生成假设性文档
            3.获取依赖+拼接文档+向量化
            4.构建过滤条件
            5.创建搜索请求+执行混合检索
            6.返回结果
            return: {"hyde_embedding_chunks":results[0]}
        :param state:
        :return:{"hyde_embedding_chunks":results[0]}
        """
        # 1.参数校验
        #-> Tuple[str, list]
        validate_rewritten_query, validate_item_names = self._validate_input(state)

        # 2.生成假设性文档 根据问题 -> LLM  ->  200-300字的问题答案
        hyde_document = self._generate_hyde_documents(validate_rewritten_query, validate_item_names)
        # 3.获取依赖+拼接文档+向量化
        #文档拼接
        embedding_document_str = f"{validate_rewritten_query}\n{hyde_document}"

        #获取客户端
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f"获取Milvus客户端失败: {e}")
            raise ""

        try:
            embedding_model = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f"获取Embedding模型失败: {e}")
            raise ""
        try:
            #向量化
            embedding_hybrid_result = generate_bge_m3_hybrid_vectors(embedding_model, [embedding_document_str], True)

            # 4.构建过滤条件
            #-> Tuple[str, Dict[str, Any]]
            expr, expr_params = item_names_filter(validate_item_names)

            # 5.创建搜索请求+执行混合检索
            #创建搜索请求
            #-> List[AnnSearchRequest]
            search_requests = create_hybrid_search_requests(
                dense_vector=embedding_hybrid_result["dense"][0],
                sparse_vector=embedding_hybrid_result["sparse"][0],
                expr=expr,
                expr_params=expr_params,
                limit=5
            )

            #执行混合检索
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
            # 6.返回结果
            return {
                "hyde_embedding_chunks":hybrid_result[0]
            }
        except Exception as e:
            self.logger.error(f"Failed to execute vector search: {e}")
            return {}


    def _validate_input(self, state) -> Tuple[str, list]:
        # 1.参数校验
        rewritten_query = state.get("rewritten_query")
        if not rewritten_query or not isinstance(rewritten_query, str):
            self.logger.error(f"Invalid rewritten_query: {rewritten_query}")
            raise StateFieldError(self.name, "rewritten_query", str)

        item_names = state.get("item_names")
        if not item_names or not isinstance(item_names, list):
            self.logger.error(f"Invalid item_names: {item_names}")
            raise StateFieldError(self.name, "item_names", str)
        return rewritten_query, item_names

    def _generate_hyde_documents(self, validate_rewritten_query, validate_item_names):
        """生成假设性文档 根据问题 -> LLM  ->  200-300字的问题答案
        :param validate_rewritten_query: LLM生成的问题
        :param validate_item_names: 商品名列表
        :return: hy_document -> str
        """

        # 获取客户端
        try:
            llm_client = AIClients.get_llm_openai(False)
        except ConnectionError as e:
            self.logger.error(f"获取LLM客户端失败: {e}")
            raise ""
        # 调用LLM
        system_prompt = f"你是一位{validate_item_names}的技术文档领域的专家,主要擅长编写技术文档、操作手册、文档规格说明"
        user_prompt = HYDE_USER_PROMPT_TEMPLATE.format(item_names=validate_item_names,
                                                       rewritten_query=validate_rewritten_query)

        llm_response = llm_client.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        if not llm_response or not llm_response.content.strip():
            self.logger.error("LLM生成假设性文档为空")
            raise ""

        # 解析结果并返回
        llm_content = llm_response.content.strip()

        return llm_content


# ================================================================== #
#                        测试入口                                   #
# ================================================================== #

if __name__ == "__main__":
    from knowledge.processor.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: HyDE 检索节点 (HydeSearchNode)")
    print("=" * 60)

    mock_state = {
        "rewritten_query": "RS-12 数字万用表如何测量直流电压？",
        "item_names": ["RS-12 数字万用表"],
    }

    print("【输入状态】:")
    print(f"  查询: {mock_state['rewritten_query']}")
    print(f"  商品: {mock_state['item_names']}")
    print("-" * 60)

    node = HyDeSearchNode()
    result = node(mock_state)

    chunks = result.get("hyde_embedding_chunks", [])
    print(f"\n【HyDE 检索结果】: {len(chunks)} 条")
    for i, chunk in enumerate(chunks, 1):
        entity = chunk.get("entity", {})
        print(f"  [{i}] chunk_id={entity.get('chunk_id')} "
              f"item_name={entity.get('item_name')} "
              f"distance={chunk.get('distance', 'N/A')}")
        content = entity.get("content", "")
        print(f"      内容: {content[:80]}...")

    print("-" * 60)
    print("测试完成")


"""
2026-11-02 20:36:01 - query.hyde_search - INFO - --- hyde_search 开始 ---
============================================================
开始测试: HyDE 检索节点 (HydeSearchNode)
============================================================
【输入状态】:
  查询: RS-12 数字万用表如何测量直流电压？
  商品: ['RS-12 数字万用表']
------------------------------------------------------------
2026-11-02 20:36:02 - knowledge.utils.client.base - INFO - ChatOpenAI LLM 客户端初始化成功
2026-11-02 20:36:05 - httpx - INFO - HTTP Request: POST https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions "HTTP/1.1 200 OK"
Loading weights: 100%|██████████| 391/391 [00:00<00:00, 705.35it/s]
2026-11-02 20:36:08 - FlagEmbedding.finetune.embedder.encoder_only.m3.runner - INFO - loading existing colbert_linear and sparse_linear---------
2026-11-02 20:36:08 - knowledge.utils.client.base - INFO - bge_m3客户端初始化成功
2026-11-02 20:36:10 - knowledge.utils.milvus_util - INFO - Milvus 混合搜索完成，共处理 1 个查询，总计找到 5 个结果
2026-11-02 20:36:10 - query.hyde_search - INFO - --- hyde_search 完成 ---

【HyDE 检索结果】: 5 条
  [1] chunk_id=470098978848389185 item_name=RS-12 数字万用表 distance=0.7930271029472351
      内容: ## 直流电流测量


注意：在10A情况下测量时间不能超过30秒，否则将可能损坏仪表或表笔。

![直流电流测量接线示意图](http://192.168.1...
  [2] chunk_id=470098978848389184 item_name=RS-12 数字万用表 distance=0.7873905897140503
      内容: ## 交流电压测量


警告：谨防触电。

若表笔长度不够不能接触到某些240V用具插座的带电部位，则可能出现插座有电而读到的数值却为0的情况。因此若无电压显示...
  [3] chunk_id=470098978848389183 item_name=RS-12 数字万用表 distance=0.4791974127292633
      内容: ## 直流电压测量


注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。

1. 将功能转盘置于V DC的位置。

2. 将黑色表笔插入负极...
  [4] chunk_id=470098978848389186 item_name=RS-12 数字万用表 distance=0.4580053687095642
      内容: ## 电阻测量


警告: 为防触电,测量前应断开电源，把所有电容放电，取出电池和拔掉电线。

1. 将功能转盘置于最高电阻Ω位置.

2. 将黑色表笔插入负极...
  [5] chunk_id=470098978848389176 item_name=RS-12 数字万用表 distance=0.45462024211883545
      内容: ## 规格

- 【直流电压】(对应功能)：量程为200mV，分辨率为0.1mV，精确度为± (0.5% reading + 2 digits)。
- 【直流电...
------------------------------------------------------------
测试完成
"""

"""hyde_result:
data: [[
{
'chunk_id': 470098978848389183, 'distance': 0.8025522232055664, 
'entity': {'item_name': 'RS-12 数字万用表', 'content': '## 直流电压测量\n\n\n注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。\n\n1. 
将功能转盘置于V DC的位置。\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。\n\n3. 将表笔尖端接触被测物,确保极性正确(红色连正极,黑色连负极)。\n\n4. 
显示屏上读取电压值。显示屏显示了精确的小数点，数值。若极性颠倒，数值前将显示负号。\n', 
'title': '## 直流电压测量', 
'chunk_id': 470098978848389183}
}, 
{
'chunk_id': 470098978848389185, 'distance': 0.7998814582824707, 
'entity': {'item_name': 'RS-12 数字万用表', 'content': '## 直流电流测量\n\n\n注意：在10A情况下测量时间不能超过30秒，否则将可能损坏仪表或表笔。\n\n
![直流电流测量接线示意图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/8eb1e59b1e3f5e200f6d947da47dcd767fe061b91e72b1ba5325869677dcdad2.jpg)\n\n1. 将黑色表笔插入负极COM端口。\n\n2. 测量直流200mA 以下的电流,将功能转盘置于最高DC mA档位，并将红色表笔插入mA端口。\n\n3. 测量直流10A时,将功能转盘置于10A档位，并将红色表笔(10A)端口。\n\n4. 断开被测电路的电源。在你想测量电流的位置打开电路绝缘层。\n\n5. 
将黑色表笔接触被测电路的负极，红色表笔接触被测电路正极。\n\n6. 接通电源。\n\n7. 在显示屏上读取读数。进行mA DC测量时,不断重调功能转盘至低mA DC档位获得高分辨率读数.读数由精确的小数点和数值表示。\n\n!
[直流电流测量接线示意图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/950918b0a12b239de83d45093fa5e6258bfa3d33848f927ecf0993f3210bf3d9.jpg)\n', 
'title': '## 直流电流测量', 
'chunk_id': 470098978848389185}
}, 
{
'chunk_id': 470098978848389184, 'distance': 0.7950997352600098, 
'entity': {'item_name': 'RS-12 数字万用表', 'content': '## 交流电压测量\n\n\n警告：谨防触电。\n\n若表笔长度不够不能接触到某些240V用具插座的带电部位，
则可能出现插座有电而读到的数值却为0的情况。因此若无电压显示，应检查表笔是否接触到了插座内的金属接口。\n\n注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。\n\n
![万用表测量交流电压接线示意图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/84c37b209829d15820d5bbe76bbc98e1bf9eddc58bd9c983fc710cb2747d341b.jpg)\n\n1. 
将功能转盘置于V AC的位置。\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。\n\n3. 将表笔尖端接触被测物。\n\n4. 显示屏上读取电压值。显示屏显示了精确的小数点，
数值和(AC,V等)符号。\n\n在显示屏上读取电压数据。不断重调功能转盘至低交流电压档位获得高分辨率读数。读数由精确的小数点和数值表示。\n', 
'title': '## 交流电压测量', 
'chunk_id': 470098978848389184}
}, 
{'chunk_id': 470098978848389172, 'distance': 0.7826939821243286, 'entity': {'item_name': 'RS-12 数字万用表', 'content': '## 安全手册\n\n\n为了您的安全，请在使用本仪表之前仔细阅读该手册:\n\n使用本表时，请勿将输入的测量值超出其所允许的量程范围。\n\n\n\n- 【功能】：输入量程为最大输入。\n- 【交/直流电压】：输入量程为直流/交流电压600V。\n- 【直流/交流电压】：输入量程为直流/交流电压600V, 200Vrms 用于200mV量程。\n- 【mA直流】：输入量程为200mA 250V快速熔断保险丝。\n- 【A DC】：输入量程为10A 250V 快速熔断保险丝(最多每15分钟，需时30秒)。\n- 【电阻,短路测试】：输入量程为250Vrms, 最多15秒。\n\n\n\n2. 在测量高压电路时，请严格注意个人及设备的安全防护措施。\n\n3. 若负极端口（COM）电压超出500V以上接地电压，请勿进行电压测试。\n\n4. 若功能开关置于电流，电阻或二极管位置时，请勿将表笔与电路相连接，否则会损坏仪表。\n\n5. 进行电阻或二极管测试时，应把电容放电并断开电源。\n\n6. 打开后盖，更换保险丝或电池之前，请关闭电源并取下表笔。\n\n7. 请勿使用仪表，直到电池盖和保险丝盖装好，螺丝拧紧。\n', 'title': '## 安全手册', 'chunk_id': 470098978848389172}}, {'chunk_id': 470098978848389186, 'distance': 0.4604644775390625, 'entity': {'item_name': 'RS-12 数字万用表', 'content': '## 电阻测量\n\n\n警告: 为防触电,测量前应断开电源，把所有电容放电，取出电池和拔掉电线。\n\n1. 将功能转盘置于最高电阻Ω位置.\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极Ω端口\n\n3. 把表笔接触被测电路或元件。测试时最好断开电路的一端，以使剩余的电路不会干扰被测电阻数值。\n\n4. 读取显示屏上读数，然后将功能转盘调至最低电阻Ω档位，通常大于实际电阻或预测电阻.读数由精确的小数点和数值表示。\n\n![万用表电阻测量接线示意图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/dfbcdd205c8748df2005169dfc3c1b55f16dfe3a15024197c9d1a6b0064a9d6e.jpg)\n',
 'title': '## 电阻测量', 'chunk_id': 470098978848389186}}]]
"""