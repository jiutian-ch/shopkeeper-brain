from typing import Tuple, List, Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState


class RrfNode(BaseNode):
    name = "rrf"
    def process(self, state: QueryGraphState) -> QueryGraphState:
        """实现一个 RRF 融合节点，将多路检索结果合并为统一的排序列表，为后续重排序提供候选集。
        1.获取各路检索结果
        2.格式规整化
        3.设置权重
        4.RRF计算
        5.排序截断
        6.更新转态并返回
        :param state: QueryGraphState
        :return: QueryGraphState
        """
        # 1.获取各路检索结果
        embedding_chunks, hyde_embedding_chunks = self._validate_input(state)

        # 2.格式规整化
        normalized_vector, normalized_hyde = self._normalize_input(embedding_chunks, hyde_embedding_chunks)

        # 3.设置权重
        rrf_inputs: List[Tuple[List, float]] = [ (normalized_vector, 1.0), (normalized_hyde, 1.0)]

        # 4.RRF计算
        # 5.排序截断
        rrf_chunks: List[Tuple[str, float]] = self._rrf(rrf_inputs, self.config.rrf_k, self.config.rrf_max_results)

        # 6.更新转态并返回
        state["rrf_chunks"] = [entity for entity,_ in rrf_chunks] # 只要文档，不要分
        # print(state["rrf_chunks"])
        return state

    def _validate_input(self, state: QueryGraphState)->Tuple[List,List]:
        #获取向量检索结果
        embedding_chunks = state.get("embedding_chunks")
        if not embedding_chunks:
            raise StateFieldError(f"向量检索结果不存在{embedding_chunks}",self.name)
        #获取HyDE检索结果
        hyde_embedding_chunks = state.get("hyde_embedding_chunks")
        if not hyde_embedding_chunks:
            raise StateFieldError(f"HyDE检索结果不存在{hyde_embedding_chunks}",self.name)

        return embedding_chunks, hyde_embedding_chunks

    def _normalize_input(self, embedding_chunks, hyde_embedding_chunks)-> Tuple[List, List]:
        """格式规整化
        传入格式
        hyde_result:
            data: [[
            {
            'chunk_id': 470098978848389183,
            'distance': 0.8025522232055664,
            'entity': {
            'item_name': 'RS-12 数字万用表',
            'content': '## 直流电压测量\n\n\n注意：正打开或关闭电源时不要进行此项测量，瞬间的强大电压将损坏仪表。\n\n1.
            将功能转盘置于V DC的位置。\n\n2. 将黑色表笔插入负极COM端口，红色表笔插入正极V端口。\n\n3. 将表笔尖端接触被测物,确保极性正确(红色连正极,黑色连负极)。\n\n4.
            显示屏上读取电压值。显示屏显示了精确的小数点，数值。若极性颠倒，数值前将显示负号。\n',
            'title': '## 直流电压测量',
            'chunk_id': 470098978848389183}
            },
            {
            'chunk_id': 470098978848389185,
            'distance': 0.7998814582824707,
            'entity': {
            'item_name': 'RS-12 数字万用表',
            'content': '## 直流电流测量\n\n\n注意：在10A情况下测量时间不能超过30秒，否则将可能损坏仪表或表笔。\n\n
            ![直流电流测量接线示意图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/8eb1e59b1e3f5e200f6d947da47dcd767fe061b91e72b1ba5325869677dcdad2.jpg)\n\n1. 将黑色表笔插入负极COM端口。\n\n2. 测量直流200mA 以下的电流,将功能转盘置于最高DC mA档位，并将红色表笔插入mA端口。\n\n3. 测量直流10A时,将功能转盘置于10A档位，并将红色表笔(10A)端口。\n\n4. 断开被测电路的电源。在你想测量电流的位置打开电路绝缘层。\n\n5.
            将黑色表笔接触被测电路的负极，红色表笔接触被测电路正极。\n\n6. 接通电源。\n\n7. 在显示屏上读取读数。进行mA DC测量时,不断重调功能转盘至低mA DC档位获得高分辨率读数.读数由精确的小数点和数值表示。\n\n!
            [直流电流测量接线示意图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/950918b0a12b239de83d45093fa5e6258bfa3d33848f927ecf0993f3210bf3d9.jpg)\n',
            'title': '## 直流电流测量',
            'chunk_id': 470098978848389185}
            }
            }]]
        hybrid_result:
            data: [[
            {
            'chunk_id': 470098978848389171,
            'distance': 0.7451764345169067,
            'entity': {
            'content': '万用表RS-12的使用\n\n![RS-PRO品牌标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/d329d008ba12d6f5eed073b52a378a6829cb4c1baef85b0d77934fa902bbb7fd.jpg)\n\n
            使用说明书\n\nRS-12\n\n编号: 123-1939\n\n数字万用表\n\n![中文标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/81735c16d6175e1dd624407b3448d8bf2039d8e22b1f9cc3941e533706a070a9.jpg)\n\nCE\n\n![RS-12数字万用表正面结构与功能标识图](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/f179d9399297a15b5d4e764602734c25302eec0b528b231f0e455ca9c76dce0b.jpg)\n',
            'title': '万用表RS-12的使用',
            'chunk_id': 470098978848389171,
            'item_name': 'RS-12 数字万用表'}
            },
            {
            'chunk_id': 470098978848389174,
            'distance': 0.7277313470840454,
             'entity': {
             'content': '## 控制与端口\n\n\n1.LCD液晶显示\n\n2.功能选择转盘\n\n3.10A端口\n\n4.COM端口\n\n5.正极端口\n\n6.
             数据保持按键\n\n7.背光按键\n\n![万用表RS-12面板布局与主要部件标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/d6946861c4592804bd8d7e75b58029565712d4dc58f855e374bf0fcf370c91dd.jpg)\n',
             'title': '## 控制与端口',
             'chunk_id': 470098978848389174,
             'item_name': 'RS-12 数字万用表'}
             }
             ]]
        :param embedding_chunks: 向量检索结果
        :param hyde_embedding_chunks: HyDE检索结果
        :return:
        """
        normalized_vector = []
        normalized_hyde = []

        if not embedding_chunks:
            raise ValueError(f"向量检索结果不存在{embedding_chunks}", self.name)
        if not hyde_embedding_chunks:
            raise ValueError(f"HyDE检索结果不存在{hyde_embedding_chunks}", self.name)

        # 向量格式规整化
        for embedding_chunk in embedding_chunks:
            embedding_entity = embedding_chunk.get("entity", {})
            if not embedding_entity:
                continue

            normalized_vector.append(embedding_entity)
        #hyDE格式规整化
        for hyde_embedding_chunk in hyde_embedding_chunks:

            hyde_entity = hyde_embedding_chunk.get("entity", {})
            if not hyde_entity:
                continue
            normalized_hyde.append(hyde_entity)

        return normalized_vector, normalized_hyde


    def _rrf(self, rrf_inputs: List[Tuple[List[dict[str,Any]], float]], rrf_k: int=60, rrf_max_results: int=10):
        """
        RRF计算
        'entity': {
             'content': '## 控制与端口\n\n\n1.LCD液晶显示\n\n2.功能选择转盘\n\n3.10A端口\n\n4.COM端口\n\n5.正极端口\n\n6.
             数据保持按键\n\n7.背光按键\n\n![万用表RS-12面板布局与主要部件标识](http://192.168.10.160:9000/knowledge-base-files/%E4%B8%87%E7%94%A8%E8%A1%A8RS-12%E7%9A%84%E4%BD%BF%E7%94%A8/d6946861c4592804bd8d7e75b58029565712d4dc58f855e374bf0fcf370c91dd.jpg)\n',
             'title': '## 控制与端口',
             'chunk_id': 470098978848389174,
             'item_name': 'RS-12 数字万用表'}
        :param rrf_inputs: 格式规整化后的检索结果
        List[Tuple[List[dict[str,Any]], float], Tuple[List[dict[str,Any]], float]]
        :param rrf_k: 常数k
        :param rrf_max_results: 最大结果数
        :return:
        """
        rrf_scores = {}
        rrf_doc = {}
        for entity_list, weight in rrf_inputs:
            for index, entity in enumerate(entity_list, 1):
                chunk_id = entity.get("chunk_id")
                if not chunk_id :
                  continue
                rrf_score = weight /(index + rrf_k)
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + rrf_score
                rrf_doc.setdefault(chunk_id, entity) # 只在第一次出现会存储。多路都有你，也只会记录一次。
        #排序
        data_result: List[Tuple[str, float]] = [(rrf_doc.get(chunk_id), score) for chunk_id, score in rrf_scores.items() or []]
        data_result_sorted: List[Tuple[str, float]] = sorted(data_result, key=lambda x: x[1], reverse=True)
        # print(data_result_sorted)

        rrf_chunks = data_result_sorted[:rrf_max_results] if rrf_max_results else data_result_sorted
        return rrf_chunks

# ================================================================== #
#                        测试入口                                   #
# ================================================================== #

if __name__ == "__main__":
    print("=" * 60)
    print("开始测试: RRF 融合节点")
    print("=" * 60)

    # 模拟两路检索结果
    # chunk_1 命中 2 路（预期最高分）
    # chunk_2 命中 2 路
    # chunk_3, chunk_4 各命中 1 路
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#3"}},
        ],
    }

    print("【输入状态】:")
    print(f"  embedding_chunks: {len(mock_state['embedding_chunks'])} 条")
    print(f"  hyde_embedding_chunks: {len(mock_state['hyde_embedding_chunks'])} 条")
    print("-" * 60)

    rrf_node = RrfNode()
    result = rrf_node.process(mock_state)

    print("\n【融合结果】:")
    for i, chunk in enumerate(result["rrf_chunks"], 1):
        print(f"[{i}] {chunk.get('chunk_id')} - {chunk.get('content')}")

    print("-" * 60)
    print("测试完成")

"""
============================================================
开始测试: RRF 融合节点
============================================================
【输入状态】:
  embedding_chunks: 3 条
  hyde_embedding_chunks: 3 条
------------------------------------------------------------
[({'chunk_id': 'chunk_1', 'content': '向量搜索结果#1'}, 0.03252247488101534), 
 ({'chunk_id': 'chunk_2', 'content': '向量搜索结果#2'}, 0.03252247488101534), 
 ({'chunk_id': 'chunk_3', 'content': '向量搜索结果#3'}, 0.015873015873015872), 
 ({'chunk_id': 'chunk_4', 'content': 'HyDE搜索结果#3'}, 0.015873015873015872)]

【融合结果】:
[1] chunk_1 - 向量搜索结果#1
[2] chunk_2 - 向量搜索结果#2
[3] chunk_3 - 向量搜索结果#3
[4] chunk_4 - HyDE搜索结果#3
------------------------------------------------------------
测试完成"""