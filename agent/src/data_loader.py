import os
from pathlib import Path
from typing import Dict, Optional, List

import pandas as pd

from src.config import CLEAN_DATA_PATH, PREDICTION_PATH


def _read_table_auto(path: Path) -> pd.DataFrame:
    """
    自动读取 csv/tsv 文本表。
    兼容：
    - 逗号分隔 ,
    - 分号分隔 ;
    - 制表符分隔 \t
    - UTF-8 / UTF-8-SIG / GBK / GB18030
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030"]
    separators = [None, ";", ",", "\t"]
    last_error = None

    for enc in encodings:
        for sep in separators:
            try:
                if sep is None:
                    df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
                else:
                    df = pd.read_csv(path, sep=sep, encoding=enc)

                df.columns = [
                    str(c).strip().replace("\ufeff", "")
                    for c in df.columns
                ]

                # 只有一列通常说明分隔符识别失败
                if len(df.columns) > 1:
                    return df

            except Exception as e:
                last_error = e

    raise RuntimeError(f"无法读取文件：{path}，最后错误：{last_error}")


class DataLoader:
    """
    数据读取模块。

    设计目标：
    1. Beijing.csv 是唯一必需文件；
    2. 预测结果文件可选；
    3. 自动兼容分号分隔 csv；
    4. 自动兼容中文字段名和早期英文别名：
       - 街道 / Name
       - 行政区 / Name_1
    """

    def __init__(self):
        self.raw_df = _read_table_auto(CLEAN_DATA_PATH)

        if Path(PREDICTION_PATH).exists():
            try:
                self.pred_df = _read_table_auto(PREDICTION_PATH)
            except Exception:
                self.pred_df = None
        else:
            self.pred_df = None

        self._normalize_columns()

    # =========================
    # 字段标准化
    # =========================
    def _normalize_columns(self) -> None:
        """统一字段名，兼容不同版本数据表。"""

        self.raw_df.columns = [
            str(c).strip().replace("\ufeff", "")
            for c in self.raw_df.columns
        ]

        rename_map = {}

        if "Name" in self.raw_df.columns and "街道" not in self.raw_df.columns:
            rename_map["Name"] = "街道"

        if "Name_1" in self.raw_df.columns and "行政区" not in self.raw_df.columns:
            rename_map["Name_1"] = "行政区"

        self.raw_df = self.raw_df.rename(columns=rename_map)

        required_raw = {"街道", "日期区间"}
        missing_raw = required_raw - set(self.raw_df.columns)

        if missing_raw:
            preview_cols = list(self.raw_df.columns)
            raise ValueError(
                "Beijing.csv 缺少字段："
                f"{missing_raw}\n"
                f"当前识别到的字段为：{preview_cols}\n"
                "常见原因：CSV 分隔符未被正确识别。请确认文件是否为分号分隔，"
                "或检查表头是否包含 街道 / 日期区间。"
            )

        self.raw_df["街道"] = self.raw_df["街道"].astype(str).str.strip()
        self.raw_df["日期区间"] = self.raw_df["日期区间"].astype(str).str.strip()

        if "行政区" in self.raw_df.columns:
            self.raw_df["行政区"] = self.raw_df["行政区"].astype(str).str.strip()

        # 预测文件是可选的
        if self.pred_df is not None:
            self.pred_df.columns = [
                str(c).strip().replace("\ufeff", "")
                for c in self.pred_df.columns
            ]

            pred_rename_map = {}

            if "Name" in self.pred_df.columns and "街道" not in self.pred_df.columns:
                pred_rename_map["Name"] = "街道"

            if "Name_1" in self.pred_df.columns and "行政区" not in self.pred_df.columns:
                pred_rename_map["Name_1"] = "行政区"

            self.pred_df = self.pred_df.rename(columns=pred_rename_map)

            if "街道" in self.pred_df.columns:
                self.pred_df["街道"] = self.pred_df["街道"].astype(str).str.strip()

            if "日期区间" in self.pred_df.columns:
                self.pred_df["日期区间"] = self.pred_df["日期区间"].astype(str).str.strip()

            if "行政区" in self.pred_df.columns:
                self.pred_df["行政区"] = self.pred_df["行政区"].astype(str).str.strip()

    # =========================
    # 字段名识别
    # =========================
    def _street_col(self) -> str:
        if "街道" in self.raw_df.columns:
            return "街道"
        if "Name" in self.raw_df.columns:
            return "Name"
        raise ValueError("原始数据中未找到街道字段：街道 / Name")

    def _date_col(self) -> str:
        if "日期区间" in self.raw_df.columns:
            return "日期区间"
        raise ValueError("原始数据中未找到日期区间字段：日期区间")

    def _district_col(self):
        if "行政区" in self.raw_df.columns:
            return "行政区"
        if "Name_1" in self.raw_df.columns:
            return "Name_1"
        return None

    # =========================
    # 可用值查询
    # =========================
    def available_streets(self) -> List[str]:
        """返回可查询的街道列表。"""
        col = self._street_col()
        return sorted(
            self.raw_df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )

    def _parse_street_selector(self, street: str):
        """解析“街道（行政区）”“行政区::街道”或普通街道名称。"""
        selector = str(street).strip()
        district = None

        for candidate in self.available_districts():
            if candidate in selector:
                district = candidate
                selector = selector.replace(f"（{candidate}）", "")
                selector = selector.replace(f"({candidate})", "")
                selector = selector.replace(candidate, "")
                selector = selector.replace("::", "")
                selector = selector.strip()
                break

        return selector, district

    def street_requires_district(self, street: str) -> bool:
        """同名街道跨行政区出现时，必须显式选择行政区。"""
        street_name, district = self._parse_street_selector(street)
        if district or "行政区" not in self.raw_df.columns:
            return False
        districts = self.raw_df.loc[
            self.raw_df["街道"] == street_name, "行政区"
        ].dropna().unique()
        return len(districts) > 1

    def street_options(self, street: str) -> List[str]:
        """返回同名街道的带行政区显示名称。"""
        street_name, _ = self._parse_street_selector(street)
        if "行政区" not in self.raw_df.columns:
            return [street_name] if street_name in self.available_streets() else []
        districts = sorted(
            self.raw_df.loc[self.raw_df["街道"] == street_name, "行政区"]
            .dropna().astype(str).unique().tolist()
        )
        return [f"{street_name}（{district}）" for district in districts]

    def available_dates(self) -> List[str]:
        """返回可查询的日期区间列表。"""
        col = self._date_col()
        return sorted(
            self.raw_df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )

    def available_districts(self) -> List[str]:
        """返回可查询的行政区列表。"""
        col = self._district_col()
        if col is None:
            return []

        return sorted(
            self.raw_df[col]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )

    def entity_catalog(self) -> List[Dict]:
        """返回170个行政区—街道实体，供Web选择器和跨模块对齐。"""
        columns = ["行政区", "街道"] if "行政区" in self.raw_df.columns else ["街道"]
        catalog = self.raw_df[columns].drop_duplicates().sort_values(columns)
        result = []
        for _, row in catalog.iterrows():
            district = row.get("行政区", "")
            street = row.get("街道")
            result.append({
                "entity_id": f"{district}_{street}" if district else street,
                "district": district,
                "street_name": street,
                "display_name": f"{street}（{district}）" if district else street,
            })
        return result

    def has_street(self, street: str) -> bool:
        """判断街道是否存在。"""
        street_name, district = self._parse_street_selector(street)
        matched = self.raw_df[self.raw_df["街道"] == street_name]
        if district and "行政区" in matched.columns:
            matched = matched[matched["行政区"] == district]
        return not matched.empty

    def has_date(self, date_range: str) -> bool:
        """判断日期区间是否存在。"""
        date_range = str(date_range).strip()
        return date_range in self.available_dates()

    # =========================
    # 记录查询
    # =========================
    def get_raw_record(self, street: str, date_range: str) -> Dict:
        """根据街道和日期区间获取 Beijing.csv 中的一条原始记录。"""

        street, district = self._parse_street_selector(street)
        date_range = str(date_range).strip()

        street_rows = self.raw_df[self.raw_df["街道"] == street]
        if district:
            street_rows = street_rows[street_rows["行政区"] == district]
        elif self.street_requires_district(street):
            options = "、".join(self.street_options(street))
            raise ValueError(f"{street}在多个行政区中存在，请明确选择：{options}")

        result = street_rows[street_rows["日期区间"] == date_range]

        if result.empty:
            available_dates = (
                self.raw_df[self.raw_df["街道"] == street]["日期区间"]
                .drop_duplicates()
                .head(10)
                .tolist()
            )

            if available_dates:
                raise ValueError(
                    f"未找到原始数据：{street}，{date_range}\n"
                    f"该街道可用日期示例：{available_dates}"
                )

            available_streets = (
                self.raw_df["街道"]
                .drop_duplicates()
                .head(20)
                .tolist()
            )

            raise ValueError(
                f"未找到街道：{street}\n"
                f"可用街道示例：{available_streets}"
            )

        return result.iloc[0].to_dict()
    def find_records_by_street(self, street: str) -> pd.DataFrame:
        """返回某街道全时期记录。"""
        street_name, district = self._parse_street_selector(street)
        if not district and self.street_requires_district(street_name):
            options = "、".join(self.street_options(street_name))
            raise ValueError(f"{street_name}在多个行政区中存在，请明确选择：{options}")
        result = self.raw_df[self.raw_df["街道"].astype(str).str.strip() == street_name]
        if district:
            result = result[result["行政区"] == district]
        return result.copy()

    def find_records_by_date(self, date_range: str) -> pd.DataFrame:
        """返回某日期区间所有街道记录。"""
        date_range = str(date_range).strip()
        return self.raw_df[self.raw_df["日期区间"].astype(str).str.strip() == date_range].copy()

    def find_records_by_district(self, district: str) -> pd.DataFrame:
        """返回某行政区全时期记录。"""
        district = str(district).strip()
        if "行政区" not in self.raw_df.columns:
            return pd.DataFrame()
        return self.raw_df[self.raw_df["行政区"].astype(str).str.strip() == district].copy()

    def summarize_dataframe(self, df: pd.DataFrame, group_name: str = "区域") -> Dict:
        """对任意记录集进行事故风险概况汇总。"""
        if df.empty:
            return {
                "group_name": group_name,
                "record_count": 0,
                "street_count": 0,
                "date_count": 0,
                "total_accidents": None,
                "mean_area_risk": None,
                "max_area_risk": None,
                "top_risk_records": [],
                "district_summary": [],
                "factor_means": {},
                "top_factor_corr": [],
            }

        df = df.copy()

        numeric_cols = [
            "accident_count",
            "Area_risk",
            "拥堵指数",
            "非机动车事故率",
            "老年人比例",
            "平均降雨量",
            "平均风速",
            "平均空气指数",
            "高峰小时事故率",
            "节假日是否发生事故",
            "路网密度（Km/平方千米）",
            "公交线密度（千米/平方千米）",
            "公交站点密度",
            "办公设施密度",
            "休闲娱乐密度",
            "医疗设施密度",
            "充电站密度",
            "日均出行次数",
            "日均行驶里程",
        ]

        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        result = {
            "group_name": group_name,
            "record_count": int(len(df)),
            "street_count": int(df["街道"].nunique()) if "街道" in df.columns else 0,
            "date_count": int(df["日期区间"].nunique()) if "日期区间" in df.columns else 0,
            "total_accidents": None,
            "mean_area_risk": None,
            "max_area_risk": None,
            "top_risk_records": [],
            "district_summary": [],
            "factor_means": {},
            "top_factor_corr": [],
        }

        if "accident_count" in df.columns:
            result["total_accidents"] = float(df["accident_count"].sum())

        if "Area_risk" in df.columns:
            result["mean_area_risk"] = float(df["Area_risk"].mean())
            result["max_area_risk"] = float(df["Area_risk"].max())

            top_df = df.sort_values("Area_risk", ascending=False).head(10)
            top_records = []

            for _, row in top_df.iterrows():
                top_records.append({
                    "街道": row.get("街道"),
                    "行政区": row.get("行政区"),
                    "日期区间": row.get("日期区间"),
                    "Area_risk": float(row.get("Area_risk")) if pd.notna(row.get("Area_risk")) else None,
                    "accident_count": float(row.get("accident_count")) if "accident_count" in df.columns and pd.notna(row.get("accident_count")) else None,
                    "拥堵指数": float(row.get("拥堵指数")) if "拥堵指数" in df.columns and pd.notna(row.get("拥堵指数")) else None,
                    "非机动车事故率": float(row.get("非机动车事故率")) if "非机动车事故率" in df.columns and pd.notna(row.get("非机动车事故率")) else None,
                    "平均降雨量": float(row.get("平均降雨量")) if "平均降雨量" in df.columns and pd.notna(row.get("平均降雨量")) else None,
                })

            result["top_risk_records"] = top_records

        if "行政区" in df.columns:
            agg_dict = {}
            if "accident_count" in df.columns:
                agg_dict["accident_count"] = "sum"
            if "Area_risk" in df.columns:
                agg_dict["Area_risk"] = "mean"

            if agg_dict:
                district_df = df.groupby("行政区").agg(agg_dict).reset_index()
                sort_col = "Area_risk" if "Area_risk" in district_df.columns else "accident_count"
                district_df = district_df.sort_values(sort_col, ascending=False)
                result["district_summary"] = district_df.to_dict(orient="records")

        for col in numeric_cols:
            if col in df.columns:
                value = df[col].mean()
                if pd.notna(value):
                    result["factor_means"][col] = float(value)

        candidate_factors = [
            "拥堵指数",
            "非机动车事故率",
            "老年人比例",
            "平均降雨量",
            "平均风速",
            "平均空气指数",
            "高峰小时事故率",
            "节假日是否发生事故",
            "路网密度（Km/平方千米）",
            "公交线密度（千米/平方千米）",
            "公交站点密度",
            "办公设施密度",
            "休闲娱乐密度",
            "医疗设施密度",
            "充电站密度",
            "日均出行次数",
            "日均行驶里程",
        ]

        if "Area_risk" in df.columns:
            corr_rows = []
            for col in candidate_factors:
                if col in df.columns:
                    valid = df[["Area_risk", col]].dropna()
                    if (
                        len(valid) >= 3
                        and valid["Area_risk"].nunique() > 1
                        and valid[col].nunique() > 1
                    ):
                        corr = valid["Area_risk"].corr(valid[col])
                        if pd.notna(corr):
                            corr_rows.append({
                                "factor": col,
                                "corr": float(corr),
                                "direction": "正相关" if corr > 0 else "负相关",
                            })

            corr_rows = sorted(corr_rows, key=lambda x: abs(x["corr"]), reverse=True)[:8]
            result["top_factor_corr"] = corr_rows

        return result

    def summarize_by_date(self, date_range: str) -> Dict:
        """仅输入日期区间时，汇总该日期区间所有街道风险。"""
        df = self.find_records_by_date(date_range)
        if df.empty:
            raise ValueError(f"未找到日期区间：{date_range}，可用日期示例：{self.available_dates()[:10]}")
        return self.summarize_dataframe(df, group_name=date_range)

    def summarize_by_street(self, street: str) -> Dict:
        """仅输入街道时，汇总该街道全时期风险。"""
        df = self.find_records_by_street(street)
        if df.empty:
            raise ValueError(f"未找到街道：{street}，可用街道示例：{self.available_streets()[:20]}")
        return self.summarize_dataframe(df, group_name=street)

    def summarize_by_district(self, district: str) -> Dict:
        """仅输入行政区时，汇总该行政区全时期风险。"""
        df = self.find_records_by_district(district)
        if df.empty:
            raise ValueError(f"未找到行政区：{district}，可用行政区示例：{self.available_districts()[:10]}")
        return self.summarize_dataframe(df, group_name=district)

    def summarize_by_streets(self, streets: List[str]) -> Dict:
        """输入多个街道时，汇总多个街道的对比风险。"""
        frames = []
        for street in streets:
            df = self.find_records_by_street(street)
            if not df.empty:
                frames.append(df)

        if not frames:
            raise ValueError(f"未找到这些街道：{streets}")

        df_all = pd.concat(frames, ignore_index=True)
        summary = self.summarize_dataframe(df_all, group_name="、".join(streets))

        comparison = []
        for street in streets:
            df = self.find_records_by_street(street)
            if df.empty:
                comparison.append({
                    "街道": street,
                    "状态": "未找到"
                })
                continue

            item = {
                "街道": street,
                "行政区": df.iloc[0].get("行政区") if "行政区" in df.columns else None,
                "记录数": int(len(df)),
                "事故总数": float(pd.to_numeric(df["accident_count"], errors="coerce").sum()) if "accident_count" in df.columns else None,
                "平均Area_risk": float(pd.to_numeric(df["Area_risk"], errors="coerce").mean()) if "Area_risk" in df.columns else None,
                "最高Area_risk": float(pd.to_numeric(df["Area_risk"], errors="coerce").max()) if "Area_risk" in df.columns else None,
            }
            comparison.append(item)

        summary["street_comparison"] = comparison
        return summary
    def get_prediction(self, street: str, date_range: str) -> Optional[Dict]:
        """
        根据街道和日期区间获取预测结果。
        如果预测文件不存在、字段不完整或没有对应记录，返回 None，不中断交互。
        """

        if self.pred_df is None:
            return None

        if "街道" not in self.pred_df.columns or "日期区间" not in self.pred_df.columns:
            return None

        street = str(street).strip()
        date_range = str(date_range).strip()

        result = self.pred_df[
            (self.pred_df["街道"] == street)
            & (self.pred_df["日期区间"] == date_range)
        ]

        if result.empty:
            return None

        return result.iloc[0].to_dict()

    def list_available_dates(self, street: str, limit: int = 20) -> List[str]:
        """返回某街道可用的日期区间。"""
        records = self.find_records_by_street(street)
        return (
            records["日期区间"]
            .drop_duplicates()
            .head(limit)
            .tolist()
        )

    # =========================
    # 原始数据格式化输出
    # =========================
    def format_raw_record_markdown(self, street: str, date_range: str) -> str:
        """将某街道某日期区间的原始数据格式化为 Markdown。"""

        record = self.get_raw_record(street, date_range)

        lines = [
            f"# {street} {date_range} 原始数据",
            "",
            "以下内容来自 `files/DATA/Beijing.csv`：",
            ""
        ]

        for key, value in record.items():
            lines.append(f"- **{key}**：{value}")

        lines.extend([
            "",
            "---",
            "",
            "如需生成正式事故风险报告，请输入：",
            "",
            f"`生成{street}在{date_range}的事故风险报告`"
        ])

        return "\n".join(lines)

    # =========================
    # 状态信息
    # =========================
    def basic_info(self) -> Dict:
        """返回基础数据状态，供其他模块调用。"""

        info = {
            "raw_data_path": str(CLEAN_DATA_PATH),
            "raw_shape": self.raw_df.shape,
            "raw_columns": list(self.raw_df.columns),
            "prediction_path": str(PREDICTION_PATH),
            "prediction_loaded": self.pred_df is not None,
        }

        if self.pred_df is not None:
            info["prediction_shape"] = self.pred_df.shape
            info["prediction_columns"] = list(self.pred_df.columns)

        return info

    def summary(self) -> Dict:
        """
        返回数据状态字典，供 accident_agent.py 的 info() 使用。
        """

        street_count = 0
        date_count = 0
        district_count = 0

        if "街道" in self.raw_df.columns:
            street_count = self.raw_df["街道"].nunique()

        if "日期区间" in self.raw_df.columns:
            date_count = self.raw_df["日期区间"].nunique()

        if "行政区" in self.raw_df.columns:
            district_count = self.raw_df["行政区"].nunique()

        prediction_available = self.pred_df is not None

        result = {
            "raw_data_path": str(CLEAN_DATA_PATH),
            "raw_shape": self.raw_df.shape,
            "raw_columns": list(self.raw_df.columns),
            "street_count": street_count,
            "entity_count": int(self.raw_df[["行政区", "街道"]].drop_duplicates().shape[0])
            if "行政区" in self.raw_df.columns else street_count,
            "date_count": date_count,
            "district_count": district_count,
            "sample_streets": self.available_streets()[:10],
            "sample_dates": self.available_dates()[:5],
            "sample_districts": self.available_districts()[:10],
            "prediction_path": str(PREDICTION_PATH),
            "prediction_loaded": prediction_available,
            "prediction_available": prediction_available,
            "prediction_shape": None,
            "prediction_columns": [],
        }

        if self.pred_df is not None:
            result["prediction_shape"] = self.pred_df.shape
            result["prediction_columns"] = list(self.pred_df.columns)

        return result
