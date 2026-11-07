from knowledge.processor.query_process.base import BaseNode, setup_logging
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients


class RerankNode(BaseNode):
    name = "rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        1.获取查询文本
        2.合并本地RRF结果
        3.合并网络搜索结果
        4.构建Query-Documentdui1
        5.Reranker计算d得分
        6.断崖检测动态截断
        7.更新状态并返回

        :param state:
        :return:
        """
        # 1.获取查询文本
        user_query = state.get("rewritten_query", "") or state.get("original_query", "")

        # 2.合并本地RRF结果与合并网络搜索结果
        multi_merge_docs: list[dict] = self._merge_multi_source_docs(state)

        # 3.构建Query-Document对
        # 4.Reranker计算d得分
        reranked_docs = self._reranker_docs(user_query, multi_merge_docs)

        # 5.断崖检测动态截断
        cutoff_docs = self._dynamic_cliff_cutoff(reranked_docs)

        # 6.更新状态并返回
        state["reranked_docs"] = cutoff_docs
        # print(state["reranked_docs"])
        # print("\n")
        # print("\n")
        # print("\n")
        return state

    def _merge_multi_source_docs(self, state):
        """合并本地RRF结果与合并网络搜索结果

        rrf_chunks:
            [{'chunk_id': 'chunk_1', 'content': '向量搜索结果#1'},
            {'chunk_id': 'chunk_2', 'content': '向量搜索结果#2'},
            {'chunk_id': 'chunk_3', 'content': '向量搜索结果#3'},
            {'chunk_id': 'chunk_4', 'content': 'HyDE搜索结果#3'}]

        web_search_docs:
            [
            {'snippet': '截至11月5日收盘,上汽集团股价报10.68元/股,总市值为1228亿元。',
            'title': '新浪汽车热点小时报丨2026年11月06日04时_今日实时汽车热点速递',
            'url': 'https://k.sina.com.cn/article_7857201856_1d45362c001908tsnw.html'},
            {'snippet': '2026/11/05/四16:00 价 26.620 均 26.160 量 0 幅 8.83% ▲▼ 成交 VOL: 0.00 MA10: 0.00 ▲▼
             'title': '小米集团-WR',
             'url': 'https://stock.finance.sina.com.cn/hkstock/quotes/81810.html'},
            {'snippet': '小米汽车 上证指数: 3686.17 2.16% +78.07 9533亿
            'title': '小米汽车',
            'url': 'https://q.stock.sohu.com/cn/bk_6999.shtml'}
            ]

        return:[{
            "source": source,
            "content": content,
            "title": title,
            "url": url,
            "chunk_id": chunk_id
        }
        ]
        """
        rrf_chunks = state.get("rrf_chunks", [])
        web_search_docs = state.get("web_search_docs", [])

        final_docs = []
        for doc in rrf_chunks:
            content = doc.get("content", "").strip()
            if not content:
                continue

            title = doc.get("title", "").strip()
            chunk_id = doc.get("chunk_id", "")
            format_doc = self._format_doc(source="local", content=content, title=title, chunk_id=chunk_id)
            final_docs.append(format_doc)

        for doc in web_search_docs:
            content = doc.get("snippet", "").strip()
            if not content:
                continue

            title = doc.get("title", "").strip()
            url = doc.get("url", "").strip()
            format_doc: dict = self._format_doc(source="web", content=content, title=title, url=url)
            final_docs.append(format_doc)

        return final_docs

    def _format_doc(self, source, content, title, url: str = "", chunk_id: str=""):
        return {
            "source": source,
            "content": content,
            "title": title,
            "url": url,
            "chunk_id": chunk_id
        }

    def _reranker_docs(self, user_query: str, multi_merge_docs: list[dict]):
        """
            # 3. 构建reranker模型的输入
                 pairs = [
                     ["什么是万用表？", "万用表是一种测量电压、电流、电阻的仪器"],
                     ["什么是万用表？", "今天天气很好"]
                 ]
            # 4.Reranker 计算得分
                scores = reranker.compute_score(pairs,normalize=True )
            :param question:
            :param multi_merge_docs:
            :return:
        """
        # 构建reranker模型的输入
        pairs = [[user_query, doc.get("content")] for doc in multi_merge_docs]

        #Reranker 计算得分
        try:
            bge_m3_rerank_client = AIClients.get_bge_m3_rerank_client()
            reranker_scores = bge_m3_rerank_client.compute_score(pairs, normalize=True)
            # print(reranker_scores)

            # 将分数合并到doc对象中
            doc_merge_score_list: list[dict] = [{**doc, "score": score} for doc, score in
                                                zip(multi_merge_docs, reranker_scores)]

            # 对文档进行排序，按照score倒数排序
            doc_sorted_list = sorted(doc_merge_score_list, key=lambda x: x["score"], reverse=True)
            # print(doc_sorted_list)
            # 返回结果
            return doc_sorted_list

        except Exception as e:
            self.logger.error(f"reranker模型生成相关性得分失败了: {e}")

            return [{**doc, "score": score} for doc, score in multi_merge_docs]

    def _dynamic_cliff_cutoff(self, reranked_docs: list[dict]):
        """
            动态断崖检测截断。
                目的，全部文档返回，可能有部分文档分值较低，属于噪音；需要去除噪音文档。
                    将相邻文档分数差值比较大的位置找到，叫做截断处。可以从断崖处进行截断。只保留断崖处之前的文档。后面文档属于噪音就不要了。
                    第一断崖 VS 最大断崖  => 取决于业务场景。
            :param reranked_docs:
                需要被断崖检测的列表。

                【重排序结果】:
                [1] score=0.9937 | local | 主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。...
                [2] score=0.9813 | web   | 主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。...
                [3] score=0.0086 | local | 今天中午去吃猪脚饭吧，这块主板外观很漂亮。...
                [4] score=0.0001 | web   | 苹果发布新款手机，A系列芯片性能提升20%。...

                rerank_max_top_k = self.config.rerank_max_top_k   # 10
                rerank_min_top_k = self.config.rerank_min_top_k   # 3
                rerank_gap_abs = self.config.rerank_gap_abs  # 0.15  差值阈值
            :return:
                截断后的列表。即：断崖处之前的高分文档。
                至少返回rerank_min_top_k个文档
        """
        rerank_max_top_k = self.config.rerank_max_top_k  # 10
        rerank_min_top_k = self.config.rerank_min_top_k  # 3
        rerank_gap_abs = self.config.rerank_gap_abs  # 0.15
        upper_bound = min(rerank_max_top_k, len(reranked_docs))
        lower_bound = min(rerank_min_top_k, upper_bound)

        #无需断崖
        if upper_bound <= lower_bound:
            return reranked_docs

        cut_off = upper_bound #断崖默认位置

        max_gap = 0.0 #记录最大断崖位置差值

        for i in range(0, upper_bound-1):
            current_score = reranked_docs[i]["score"]
            next_score = reranked_docs[i+1]["score"]
            gap = next_score - current_score
            if gap > rerank_gap_abs and max_gap < gap:
                max_gap = gap
                cut_off = i+1
        cut_off = max(cut_off, lower_bound)
        return reranked_docs[:cut_off]

# ================================================================== #
#                        测试入口                                     #
# ================================================================== #

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    setup_logging()

    print("=" * 60)
    print("开始测试: 重排序节点 (RerankNode)")
    print("=" * 60)

    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {"chunk_id": "local_1", "title": "主板维修手册",
             "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
            {"chunk_id": "local_2", "title": "闲聊",
             "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
        ],
        "web_search_docs": [
            {"url": "https://example.com/repair", "title": "短路查修指南",
             "snippet": "主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。"},
            {"url": "https://example.com/news", "title": "科技新闻",
             "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
        ],
    }
    # mock_state = {
    #     "rewritten_query": "怎么测这块主板的短路问题？",
    #     "rrf_chunks": [
    #         {"chunk_id": "local_1", "title": "主板维修手册",
    #          "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"}
    #     ]
    # }

    print("【输入状态】:")
    print(f"  查询: {mock_state['rewritten_query']}")
    print(f"  本地文档: {len(mock_state['rrf_chunks'] or [])} 篇")
    print(f"  网络文档: {len(mock_state['web_search_docs'] or [])} 篇")
    print("-" * 60)

    node = RerankNode()
    result = node.process(mock_state)

    print("\n【重排序结果】:")
    for i, doc in enumerate(result["reranked_docs"], 1):
        score = doc.get('score')
        score_str = f"{score:.4f}" if score is not None else "N/A"
        print(f"[{i}] score={score_str} | {doc['source']:5} | {doc['content'][:50]}...")

    print("-" * 60)
    print("测试完成")