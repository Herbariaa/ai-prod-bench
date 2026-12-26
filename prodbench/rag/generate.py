from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PREFIXES = [
    "星河", "远山", "华辰", "云启", "启明", "鼎盛", "海岳", "嘉禾",
    "瑞光", "安澜", "清源", "博远", "恒泰", "新程", "锦程", "晨曦",
    "东岳", "南山", "北辰", "中科", "天成", "金桥", "银河", "蓝海",
    "绿洲", "磐石", "翔宇", "致远", "鼎新", "联创", "汇智", "康宁",
    "弘毅", "朗润", "明德", "泰和", "同创", "万象", "信达", "卓越",
]

INDUSTRIES = [
    ("工业阀门", "流体控制设备", "精密"),
    ("新能源电池", "动力电池", "能源"),
    ("医疗器械", "医疗设备", "医疗"),
    ("企业软件", "企业级软件", "软件"),
    ("物流装备", "智能物流设备", "物流"),
    ("环保材料", "绿色材料", "材料"),
    ("汽车零部件", "汽车配件", "汽车"),
    ("半导体设备", "芯片制造设备", "装备"),
]

FEATURES = [
    ("海外收入占比超过40%", "出海业务占比高"),
    ("前五大客户收入占比较高", "大客户依赖明显"),
    ("正在扩建华东产能", "在华东扩产"),
    ("研发投入连续三年增长", "持续加码研发"),
    ("应收账款周转有所放缓", "回款变慢"),
    ("毛利率受原材料价格影响较大", "成本受大宗商品价格影响"),
    ("采用经销为主的销售模式", "主要靠经销商销售"),
    ("订单以长周期项目为主", "项目制订单周期长"),
]

ATTRIBUTES = [
    ("营业收入同比增速", "revenue_growth", "经营表现"),
    ("净利率", "net_margin", "经营表现"),
    ("资产负债率", "debt_ratio", "财务结构"),
    ("经营活动现金流净额", "operating_cash_flow", "财务结构"),
    ("前五大客户收入占比", "customer_concentration", "客户与风险"),
]


def _values(i: int) -> dict[str, float]:
    return {
        "revenue_growth": round(8.0 + (i * 7) % 25, 1),
        "net_margin": round(5.0 + (i * 3) % 12, 1),
        "debt_ratio": round(25.0 + (i * 5) % 40, 1),
        "operating_cash_flow": round(0.3 + ((i * 13) % 40) / 10, 1),
        "customer_concentration": round(25.0 + (i * 9) % 50, 1),
    }


def _company(i: int) -> dict[str, Any]:
    industry, industry_synonym, suffix = INDUSTRIES[i % len(INDUSTRIES)]
    feature, feature_synonym = FEATURES[i % len(FEATURES)]
    name = f"{PREFIXES[i]}{suffix}"
    values = _values(i)
    return {
        "name": name,
        "industry": industry,
        "industry_synonym": industry_synonym,
        "feature": feature,
        "feature_synonym": feature_synonym,
        "values": values,
    }


def build_dataset(n_companies: int = 40) -> dict[str, list[dict[str, Any]]]:
    """Build a deterministic synthetic corpus, 5 queries per company.

    The qrels are exact by construction: each query points to the section that
    contains the requested number. The corpus is synthetic and must not be
    presented as real company or investment data.
    """

    if n_companies > len(PREFIXES):
        raise ValueError(f"n_companies must be <= {len(PREFIXES)}")
    if n_companies < 1:
        raise ValueError("n_companies must be positive")

    docs: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[dict[str, Any]] = []

    for i in range(n_companies):
        company = _company(i)
        name = company["name"]
        doc_id = f"doc_{i:03d}"
        values = company["values"]
        meta = (
            f"公司：{name}；行业：{company['industry']}；"
            f"特征：{company['feature']}。"
        )
        section_texts = [
            (
                "公司概况",
                f"{name}是一家专注于{company['industry']}的企业，"
                f"{company['feature']}。",
            ),
            (
                "经营表现",
                f"2025年，公司实现营业收入同比增长{values['revenue_growth']}%，"
                f"净利率为{values['net_margin']}%。",
            ),
            (
                "财务结构",
                f"截至2025年末，公司资产负债率为{values['debt_ratio']}%，"
                f"经营活动现金流净额为{values['operating_cash_flow']}亿元。",
            ),
            (
                "客户与风险",
                f"公司前五大客户收入占比为{values['customer_concentration']}%，"
                "主要风险包括下游需求不及预期和行业竞争加剧。",
            ),
            (
                "研发与创新",
                f"{name}持续投入研发，研发费用率保持在行业中等偏上水平，"
                "研发团队覆盖产品设计、工艺和测试环节。",
            ),
            (
                "行业与竞争",
                f"{name}所处的{company['industry']}行业参与者较多，"
                "竞争主要集中在交付能力、产品一致性和服务响应速度。",
            ),
            (
                "管理层",
                f"{name}核心管理团队稳定，主要成员具有多年{company['industry']}"
                "从业经验，公司实行职业经理人制度。",
            ),
            (
                "未来规划",
                f"{name}计划继续围绕主业投入，提升产能利用率和产品附加值，"
                "并根据订单情况安排资本开支。",
            ),
            (
                "客户结构",
                f"{name}的客户以长期合作客户为主，前五大客户合作年限普遍超过三年，"
                "但本节不披露具体收入占比。",
            ),
            (
                "现金流管理",
                f"{name}对应收账款和存货进行月度跟踪，经营活动现金流是公司"
                "内部考核的重点指标之一。",
            ),
        ]
        sections = []
        for s_idx, (heading, body) in enumerate(section_texts):
            chunk_id = f"{doc_id}_sec_{s_idx}"
            text = f"# {name} · {heading}\n{meta}\n\n{body}"
            sections.append(
                {"chunk_id": chunk_id, "heading": heading, "text": text}
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": name,
                    "heading": heading,
                    "text": text,
                }
            )
        docs.append(
            {
                "doc_id": doc_id,
                "title": name,
                "industry": company["industry"],
                "feature": company["feature"],
                "sections": sections,
            }
        )

        named_attrs = {i % len(ATTRIBUTES), (i + 1) % len(ATTRIBUTES)}
        for a_idx, (question, _key, heading) in enumerate(ATTRIBUTES):
            query_id = f"q{i * len(ATTRIBUTES) + a_idx:04d}"
            if a_idx in named_attrs:
                query_type = "named"
                query = f"{name}2025年的{question}是多少？"
            else:
                query_type = "descriptor"
                query = (
                    f"那家做{company['industry_synonym']}、"
                    f"{company['feature_synonym']}的公司，"
                    f"2025年的{question}是多少？"
                )
            relevant_chunk = next(
                s["chunk_id"] for s in sections if s["heading"] == heading
            )
            queries.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "type": query_type,
                    "doc_id": doc_id,
                    "chunk_id": relevant_chunk,
                }
            )
            qrels.append(
                {
                    "query_id": query_id,
                    "chunk_id": relevant_chunk,
                    "relevance": 1,
                }
            )

    return {"docs": docs, "chunks": chunks, "queries": queries, "qrels": qrels}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_dataset(out_dir: Path, n_companies: int = 40) -> dict[str, list[dict[str, Any]]]:
    dataset = build_dataset(n_companies)
    write_jsonl(out_dir / "corpus.jsonl", dataset["docs"])
    write_jsonl(out_dir / "chunks.jsonl", dataset["chunks"])
    write_jsonl(out_dir / "queries.jsonl", dataset["queries"])
    write_jsonl(out_dir / "qrels.jsonl", dataset["qrels"])
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic RAG benchmark.")
    parser.add_argument("--out", default="data", type=Path)
    parser.add_argument("--n-companies", default=40, type=int)
    args = parser.parse_args()
    data = write_dataset(args.out, args.n_companies)
    print(
        f"wrote {len(data['chunks'])} chunks, {len(data['queries'])} queries "
        f"to {args.out}"
    )


if __name__ == "__main__":
    main()
