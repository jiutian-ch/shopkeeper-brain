import asyncio
import json
from datetime import timedelta
from typing import Dict, Tuple

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState


class WebSearchMcpNode(BaseNode):
    name = "web_search_mcp"

    def process(self, state: QueryGraphState) -> Dict:
        """ 通过 MCP 协议调用外部搜索服务，获取与用户查询相关的网络搜索结果。
            1.参数校验
            2.建立MCP连接并调用搜索工具
            3.解析搜索结果
            4.更新State返回结果
        """
        # 1.参数校验
        validated_rewritten_query, validated_item_names = self._validate_input(state)

        # 2~3.建连、调用工具、解析结果
        try:
            web_search_docs = asyncio.run(self._web_mcp(validated_rewritten_query))
        except Exception as e:
            # 并行分支失败不能打断整张图，降级为空结果
            self.logger.error(f"web_search_mcp 调用失败，降级为空结果: {e}")
            web_search_docs = []

        # print(web_search_docs)
        # print("\n")
        # print("\n")
        # print("\n")

        # 4.更新State返回结果
        return {
            "web_search_docs": web_search_docs
        }

    def _validate_input(self, state) -> Tuple[str, list]:
        # 1.参数校验
        rewritten_query = state.get("rewritten_query")
        if not rewritten_query or not isinstance(rewritten_query, str):
            self.logger.error(f"Invalid rewritten_query: {rewritten_query}")
            raise StateFieldError(self.name, "rewritten_query", str)

        item_names = state.get("item_names")
        if not item_names or not isinstance(item_names, list):
            self.logger.error(f"Invalid item_names: {item_names}")
            raise StateFieldError(self.name, "item_names", list)
        return rewritten_query, item_names

    async def _web_mcp(self, validated_rewritten_query, max_retry_attempts: int = 2):
        """ 连接 DashScope MCP 服务并调用 bailian_web_search，失败时重试。"""
        last_error = None
        for attempt in range(max_retry_attempts + 1):
            try:
                async with streamablehttp_client(
                    url=self.config.mcp_dashscope_base_url,
                    headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                    timeout=timedelta(seconds=300),
                    sse_read_timeout=timedelta(seconds=300),
                ) as (read_stream, write_stream, _):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        execute_tool_result = await session.call_tool(
                            "bailian_web_search",
                            {"query": validated_rewritten_query, "count": 3}
                        )
                        return self._parse_tool_result(execute_tool_result)
            except Exception as e:
                last_error = e
                self.logger.warning(f"web_search_mcp 第 {attempt + 1} 次尝试失败: {e}")
        raise last_error

    def _parse_tool_result(self, execute_tool_result) -> list:
        """ 解析 MCP 工具返回，抽取 pages 中的 snippet/title/url。"""
        if not execute_tool_result or not execute_tool_result.content:
            return []
        if getattr(execute_tool_result, "isError", False):
            self.logger.error(f"MCP 工具返回错误: {execute_tool_result.content}")
            return []

        text = getattr(execute_tool_result.content[0], "text", None)
        if not text:
            return []
        try:
            text_json = json.loads(text)
        except json.JSONDecodeError as e:
            self.logger.error(f"MCP 返回内容不是合法 JSON: {e}")
            return []

        pages = (text_json or {}).get("pages")
        if not pages:
            return []

        web_search_docs = [
            {
                "snippet": page.get("snippet"),
                "title": page.get("title"),
                "url": page.get("url")
            }
            for page in pages
        ]
        self.logger.debug(f"web_search_mcp 命中 {len(web_search_docs)} 条结果")
        return web_search_docs


if __name__ == '__main__':
    setup_logging = None  # 占位，实际见下方 import

    from knowledge.processor.query_process.base import setup_logging

    state = {
        "rewritten_query": "今天的小米汽车的股价是多少",
        "item_names": ["RS-12 数字万用表"]
    }

    web_mcp_search = WebSearchMcpNode()
    result = web_mcp_search(state)

    for r in result.get('web_search_docs', []):
        print(json.dumps(r, ensure_ascii=False, indent=2))


"""
{
  "snippet": "小米集团-w早盘涨超4% 10月汽车交付年内首次突破5万辆 source: 新浪港股 datetime: 2026-11-02t11:18:30+08:00 importance: 0 canonical_url: https://finance.sina.com.cn/stock/hkstock/marketalerts/2026-11-02/doc-inixiiqx2277918.shtml --- 小米集团-w(01810)早盘涨超4%,截至发稿,股价上涨4.46%,现报27.66港元,成交额21.660亿港元。 小米汽车10月单月交付量年内首次超过5万辆,并连续七个月月销超过3万辆,今年前十个月累计交付约34万辆。有业内人士称,自小米澎程系列上市后,市场热度不减,为小米汽车提供了新的增长点。中金公司研报指出,澎程系列正式交付,看好新老车型推动销量持续增长。该行看好公司今年四季度交付量大幅提升,并带动盈利能力修复。",
  "title": "http://finance.sina.com.cn/stock/hkstock/marketalerts/2026-11-02/doc-inixiiqx2277918.shtml.md",
  "url": "http://finance.sina.com.cn/stock/hkstock/marketalerts/2026-11-02/doc-inixiiqx2277918.shtml.md"
}
{
  "snippet": "小米汽车公告 富奥股份:关于举办2026年第三季度网上业绩说明会的公告 三联锻造:芜湖三联锻造股份有限公司关于中证中小投资者服务中心有限责任公司公开征集表决权的公告 京东方A:051-2026年11月1日投资者关系活动记录表 比亚迪:2026年10月产销快报 比亚迪:H股公告(股份发行人及根据《上市规则》第十九B章上市的香港预托证券发行人的证券变动月报表) 亨通光电:亨通光电关于公司董事长提议公司回购股份的提示性公告 北汽蓝谷:子公司2026年10月份产销快报 蓝思科技:2026年10月30日投资者关系活动记录表 京东方B:2026年三季度报告(英文版) 京东方A:2026年前三季度计提资产减值准备的公告 京东方A:2026年三季度报告 小米汽车 小米汽车涨幅榜 小米汽车跌幅榜 股票代码 股票简称 相关链接 最新价 涨跌幅 涨跌额 成交量 换手率 小米汽车资金流入榜 5日资金流向 10日资金流向  股票代码 股票简称 相关链接 最新价 涨跌幅 主力净流入 主力净流入占比 小米汽车市场表现 <table><tr><th>名称</th><th>近3个月累计涨跌幅</th><th>近3个月最大跌幅</th><th>近3个月最大涨幅</th></tr><tr><td>小米汽车</td><td>-7.29%</td><td>-10.89%</td><td>9.32%</td></tr></table> 小米汽车个股排行-市盈率 <table><tr><th>类型</th><th>江波龙</th><th>厦门信达</th><th>华域汽车</th><th>中电港</th><th>重百集团</th></tr><tr><td>市盈率/倍</td><td>5.25</td><td>5.64</td><td>8.83</td><td>9.98</td><td>10.11</td></tr></table> 小米汽车个股排行-每股收益 <table><tr><th>报告期</th><th>江波龙</th><th>宁德时代</th><th>德赛西威</th><th>震裕科技</th><th>亨通光电</th></tr><tr><td>三季报/元</td><td>31.16</td><td>13.95</td><td>3.08</td><td>2.74</td><td>2.50</td></tr></table> 小米汽车个股排行-总市值 <table><tr><th>类型</th><th>宁德时代</th><th>比亚迪</th><th>京东方A</th><th>汇川技术</th><th>福耀玻璃</th></tr><tr><td>总市值/亿</td><td>11225.71</td><td>7661.18</td><td>1622.54</td><td>1516.30</td><td>1404.82</td></tr></table>",
  "title": "行业",
  "url": "https://stock.eastmoney.com/hangye/hy1155.html"
}
{
  "snippet": "11月2日小米汽车板块涨幅达2% 全新妙想投研助理,立即体验   11月2日11点22分,小米汽车板块指数报1378.328点,涨幅达2%,成交405.42亿元,换手率1.69%。   板块个股中,涨幅最大的前5个股为:富特科技报36.60元,涨13.21%;欣旺达报17.88元,涨11.33%;慧博云通报29.70元,涨6.64%;浙文互联报6.79元,涨6.26%;隆利科技报10.22元,涨6.24%。",
  "title": "11月2日小米汽车板块涨幅达2%",
  "url": "https://finance.eastmoney.com/a/202611023918410675.html"
}

"""