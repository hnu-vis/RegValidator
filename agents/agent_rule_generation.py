from typing import List, Dict, Union, Any, Optional
from openai import OpenAI
import cx_Oracle
import json
import numpy as np
import pandas as pd
import warnings
from agents.dists import comp_dist, comp_dist_multi_field
from dataset_config.base_config import DatasetConfig
from config import DB_CONFIG

DEFAULT_PARAMS = {
    "TOTAL_DAYS": 50,
    "LEN_PER_DAY": 1000,
    "ANOMALY_THRESHOLD": 3,
    "SCALE_RANGE_START": 1,
    "SCALE_RANGE_END": 11,
    "SCALE_RANGE_STEP": 1,
    "PREPROCESS_DATE_DIFF": True,
    "BUDGET_LIST": [
        0.0005,
        0.001,
        0.005,
        0.01,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
    ],
    "EXPECTED_PRECISION_NORM_LIST": [
        0.84134,
        0.93319,
        0.97725,
        0.99379,
        0.99865,
        0.99977,
        0.9999,
        0.9999,
        0.9999,
        0.9999,
    ],
    "NUMERIC_FIELDS": {
        "fdtd": [
            "transaction_amount",
            "account_balance",
            "daily_transaction_count",
            "avg_transaction_amount_7d",
            "card_age",
            "transaction_distance",
            "risk_score",
        ],
        "ccfd": [
            "amt",
            "lat",
            "longitude",
            "city_pop",
            "unix_time",
            "merch_lat",
            "merch_long",
        ],
        "healthcare": [
            "inscclaimamtreimbursed",
            "deductibleamtpaid",
            "noofmonths_partacov",
            "noofmonths_partbcov",
            "ipannualreimbursementamt",
            "ipannualdeductibleamt",
            "opannualreimbursementamt",
            "opannualdeductibleamt",
        ],
    },
    "DATE_FIELDS": {
        "fdtd": ["Timestamp"],
        "ccfd": ["trans_date_trans_time"],
        "healthcare": [
            "claimstartdt",
            "claimenddt",
            "admissiondt",
            "dischargedt",
            "dob",
            "dod",
        ],
    },
}


def batch_rule_generation(
    ideas: Optional[List[str]] = None,
    llm_config: Optional[dict] = None,
    dataset_config: Optional[DatasetConfig] = None,
) -> List["RuleGeneration"]:
    rule_gen_instances = []
    if not ideas:
        print("警告：未传入检测需求列表，返回空实例列表")
        return rule_gen_instances

    for idx, idea in enumerate(ideas):
        audit_id = idea["audit_id"]
        print(f"\n===== 开始处理第{audit_id}个检测需求 =====")
        print(f"检测需求内容：\n{idea}")

        sql_fields = idea["required_fields"]
        if len(sql_fields) > 1:
            for field in sql_fields:
                if field.lower() == dataset_config.sample_id_field.lower():
                    sql_fields.remove(field)

        rule_gen = RuleGeneration(
            idea=idea,
            sql_fields=sql_fields,
            audit_id=audit_id,
            llm_config=llm_config,
            dataset_config=dataset_config,
        )
        try:
            rules = rule_gen.generate_rules()
            print(f"第{audit_id}个检测需求规则生成完成，规则数：{len(rules)}")
            rule_gen_instances.append(rule_gen)
        except Exception as e:
            print(f"第{audit_id}个检测需求规则生成失败：{str(e)}")

    return rule_gen_instances


class RuleGeneration:
    def __init__(
        self,
        idea: str = "",
        sql_fields: Optional[List[str]] = None,
        audit_id: str = "",
        llm_config: Optional[dict] = None,
        dataset_config: Optional[DatasetConfig] = None,
    ):
        self.idea = idea
        self.sql_fields = sql_fields or []
        self.audit_id = audit_id
        self.llm_config = llm_config or {}
        self.dataset_config = dataset_config

        self._init_db_connection()

        self._init_llm_client()

        self.total_days = DEFAULT_PARAMS["TOTAL_DAYS"]
        self.len_per_day = DEFAULT_PARAMS["LEN_PER_DAY"]
        self.anomaly_threshold = DEFAULT_PARAMS["ANOMALY_THRESHOLD"]

        self.is_numeric = True
        self.dist_class = []
        self.scale_range = None
        self.budget_list = None
        self.exp_preci_loss_arr = None
        self.num_dist = 0
        self.dist_cache = None
        self.sel_metrics = None
        self.removed_dist_idx = []
        self.threshold_info = {}
        self.z_max_verbose = None
        self.z_min_verbose = None

        self.cached_original_dfs: Optional[List[pd.DataFrame]] = None
        self.cached_rules: Optional[List[Any]] = None
        self.cached_critical_field: Optional[str] = None
        self.cached_key_fields: Optional[List[str]] = None

    def _init_db_connection(self) -> None:
        try:
            conn_str = f"{DB_CONFIG['user']}/{DB_CONFIG['password']}@{DB_CONFIG['host']}/{DB_CONFIG['service_name']}"
            self.connection = cx_Oracle.connect(conn_str)
            self.connection.call_timeout = 5 * 60 * 1000
            print(f"[{self.audit_id}] 数据库连接初始化成功")
        except Exception as e:
            raise RuntimeError(f"[{self.audit_id}] 数据库连接失败：{str(e)}")

    def _init_llm_client(self) -> None:
        try:
            self.client = OpenAI(
                api_key=self.llm_config.get("api_key"),
                base_url=self.llm_config.get("base_url"),
            )
            print(f"[{self.audit_id}] LLM客户端初始化成功")
        except Exception as e:
            raise RuntimeError(f"[{self.audit_id}] LLM客户端初始化失败：{str(e)}")

    def _convert_fields_to_lower(self, sampling_info: Dict[str, Any]) -> Dict[str, Any]:
        if "KeyFields" in sampling_info and isinstance(
            sampling_info["KeyFields"], list
        ):
            sampling_info["KeyFields"] = [f.strip().lower() for f in self.sql_fields]

        if "MostCriticalField" in sampling_info and isinstance(
            sampling_info["MostCriticalField"], str
        ):
            sampling_info["MostCriticalField"] = (
                sampling_info["MostCriticalField"].strip().lower()
            )

            if (
                sampling_info["MostCriticalField"]
                in DEFAULT_PARAMS["NUMERIC_FIELDS"][self.dataset_config.dataset]
                or sampling_info["MostCriticalField"]
                in DEFAULT_PARAMS["DATE_FIELDS"][self.dataset_config.dataset]
            ):
                sampling_info["Numeric"] = True
            else:
                sampling_info["Numeric"] = False

        print(
            f"[{self.audit_id}] 字段名小写转换完成：KeyFields={sampling_info.get('KeyFields')}, MostCriticalField={sampling_info.get('MostCriticalField')}"
        )
        return sampling_info

    def generate_credit_card_sampling_queries(
        self,
    ) -> Dict[str, Union[str, List[str], bool]]:
        print(f"[{self.audit_id}] 开始调用LLM生成抽样配置")
        if not self.dataset_config:
            raise ValueError(f"[{self.audit_id}] 数据集配置未初始化，无法生成LLM提示词")

        try:

            idea = self.idea
            audit_idea = {
                "audit_idea": idea["audit_idea"],
                "policy_document": idea["policy_document"],
                "clause": idea["clause"],
                "required_tables": idea["required_tables"],
                "required_fields": idea["required_fields"],
            }
            messages = self.dataset_config.get_messages(agent_type="rule_generator")
            messages[1]["content"] = messages[1]["content"].format(
                data_info=idea["extracted_fields_info"], idea=audit_idea
            )

            response = self.client.chat.completions.create(
                model=self.llm_config.get("model"),
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            ans = response.choices[0].message.content
            print(f"[{self.audit_id}] LLM返回结果：{ans}")

            sampling_info = json.loads(ans)
            sampling_info = self._convert_fields_to_lower(sampling_info)

            return {k: v for k, v in sampling_info.items() if v is not None}

        except Exception as e:
            print(f"[{self.audit_id}] LLM生成抽样配置失败，使用默认配置：{str(e)}")

            return {
                "Oracle": "select * from credit_card_transactions",
                "KeyFields": [],
                "MostCriticalField": "",
                "AnomalyLogic": "frequency_anomaly",
                "Numeric": True,
            }

    def convert_time_fields_to_timestamp(
        self, df: pd.DataFrame, fields: List[str]
    ) -> pd.DataFrame:
        df_copy = df.copy()

        for field in fields:
            if field not in df_copy.columns:
                print(f"提示：字段 {field} 不存在于DataFrame中，跳过转换")
                continue

            col = df_copy[field]

            if col.dtype == "object" and not pd.api.types.is_datetime64_any_dtype(col):

                df_copy[field] = pd.to_datetime(col, errors="coerce", utc=True)

            dt_dtype = df_copy[field].dtype
            if str(dt_dtype).startswith("datetime64"):
                try:

                    if (
                        hasattr(df_copy[field].dt, "tz")
                        and df_copy[field].dt.tz is not None
                    ):
                        df_copy[field] = df_copy[field].dt.tz_convert("UTC")

                    valid_mask = df_copy[field].notna()

                    df_copy.loc[valid_mask, field] = (
                        df_copy.loc[valid_mask, field].astype("int64") // 10**9
                    ).astype("float64")

                    df_copy.loc[~valid_mask, field] = pd.NA

                except Exception as e:
                    print(f"错误：字段 {field} 时间戳转换失败: {str(e)}")

                    continue

        return df_copy

    def execute_sampling_query(
        self, query: str, len_per_day: int, total_days: int = 50
    ) -> List[pd.DataFrame]:
        print(
            f"[{self.audit_id}] 开始执行数据库抽样查询，总天数={total_days}，每天样本量={len_per_day}"
        )
        daily_dfs = []
        cursor = None
        try:
            cursor = self.connection.cursor()
            for day in range(total_days):
                try:
                    cursor.execute(query)
                    day_data = cursor.fetchmany(len_per_day)

                    if not day_data:
                        raise ValueError(f"[{self.audit_id}] 抽样无结果，跳过")

                    column_names = [desc[0].lower() for desc in cursor.description]
                    day_df = pd.DataFrame(day_data, columns=column_names)

                    for col in day_df.columns:
                        if day_df[col].dtype in ["int64", "float64"]:

                            fill_val = 0
                        else:

                            fill_val = "null"
                        day_df[col] = day_df[col].fillna(fill_val)

                    time_fields = [
                        col
                        for col in day_df.columns
                        if col.lower()
                        in DEFAULT_PARAMS["DATE_FIELDS"][self.dataset_config.dataset]
                    ]
                    if time_fields:
                        day_df = self.convert_time_fields_to_timestamp(
                            day_df, time_fields
                        )

                    daily_dfs.append(day_df)

                except Exception as e:
                    print(f"[{self.audit_id}] 抽样失败：{str(e)}")
                    continue

            missing_days = total_days - len(daily_dfs)
            if missing_days > 0:
                print(
                    f"[{self.audit_id}] 存在{missing_days}天抽样失败，填充最后有效天数据"
                )
                last_valid_df = daily_dfs[-1].copy() if daily_dfs else pd.DataFrame()
                for _ in range(missing_days):
                    daily_dfs.append(last_valid_df.copy())

            print(f"[{self.audit_id}] 数据库抽样完成，有效天数={len(daily_dfs)}")
            return daily_dfs

        except Exception as e:
            print(f"[{self.audit_id}] 数据库抽样整体失败：{str(e)}")
            return [pd.DataFrame() for _ in range(total_days)]

        finally:
            if cursor:
                cursor.close()

    def _generate_anomaly_samples(
        self,
        df: pd.DataFrame,
        anomaly_logic: str,
        key_fields: List[str],
        critical_field: str,
    ) -> pd.DataFrame:
        print(
            f"[{self.audit_id}] 开始生成异常样本，异常类型={anomaly_logic}，关键字段={critical_field}"
        )
        if df.empty or not critical_field:
            print(f"[{self.audit_id}] 原始样本为空或关键字段无效，返回原样本")
            return df.copy()

        df_anom = df.copy()
        df_anom.columns = df_anom.columns.str.lower()

        actual_col = next(
            (c for c in df_anom.columns if c.lower() == critical_field.lower()), None
        )
        if not actual_col:
            print(f"[{self.audit_id}] 关键字段{critical_field}未找到，返回原样本")
            return df_anom

        anomalies = []
        if anomaly_logic == "unit_change":
            for scale in [10, 100]:
                tmp = df.copy()
                tmp[actual_col] = tmp[actual_col] * scale
                anomalies.append(tmp)
            print(f"[{self.audit_id}] 单位变更异常生成完成")
        elif anomaly_logic == "data_volume_change":
            for mul in [2, 10]:
                tmp = pd.concat([df] * mul, ignore_index=True)
                anomalies.append(tmp)
            print(f"[{self.audit_id}] 数据量变化异常生成完成")
        elif anomaly_logic == "distribution_shift":
            for p in [0.1, 0.5]:
                tmp = df.copy()
                col = tmp[actual_col].dropna()
                if len(col) == 0:
                    continue

                freq = col.value_counts()
                rare = freq.nsmallest(int(len(freq) * p)).index
                if len(rare) == 0:
                    continue

                new_vals = np.random.choice(rare, size=len(tmp), replace=True)
                tmp[actual_col] = new_vals
                anomalies.append(tmp)
            print(f"[{self.audit_id}] 分布偏移异常生成完成")

        else:
            anomalies.append(df.copy())
            print(f"[{self.audit_id}] 不支持的异常类型{anomaly_logic}，返回原样本")

        return anomalies

    def comp_hist_dist_cache(
        self, df_list: List[pd.DataFrame], col: List[str]
    ) -> np.ndarray:
        print(f"[{self.audit_id}] 开始计算历史距离缓存，涉及字段={col}（多字段处理）")
        hist_dist_cache = np.zeros((self.total_days - 1, self.num_dist))

        for prev_day in range(self.total_days - 2):
            curr_day = prev_day + 1
            try:

                sample_p = df_list[curr_day][col].dropna()
                sample_q = df_list[prev_day][col].dropna()

                if len(col) == 1:

                    sample_p_series = (
                        sample_p.iloc[:, 0]
                        if isinstance(sample_p, pd.DataFrame)
                        else sample_p
                    )
                    sample_q_series = (
                        sample_q.iloc[:, 0]
                        if isinstance(sample_q, pd.DataFrame)
                        else sample_q
                    )
                    if self.is_numeric:
                        dists = comp_dist(
                            sample_p_series, sample_q_series, dtype="numeric"
                        )
                    else:
                        dists = comp_dist(
                            sample_p_series, sample_q_series, dtype="category"
                        )
                else:

                    dists = comp_dist_multi_field(
                        sample_p, sample_q, self.cached_critical_field
                    )

                dists = np.array(dists)
                if len(dists) < self.num_dist:
                    dists = np.pad(dists, (0, self.num_dist - len(dists)), "constant")
                elif len(dists) > self.num_dist:
                    dists = dists[: self.num_dist]

                hist_dist_cache[curr_day] = dists

            except Exception as e:
                hist_dist_cache[curr_day] = hist_dist_cache[prev_day]
                print(
                    f"[{self.audit_id}] 第{curr_day}天距离计算失败，复用前一天数据：{str(e)}"
                )

        print(
            f"[{self.audit_id}] 历史距离缓存计算完成，缓存形状={hist_dist_cache.shape}"
        )
        return hist_dist_cache

    def pred_result(
        self, dists: np.ndarray, mu: np.ndarray, sigma: np.ndarray
    ) -> np.ndarray:

        z_max = mu + self.scale_range * sigma
        z_min = mu - self.scale_range * sigma
        self.z_max_verbose = z_max
        self.z_min_verbose = z_min

        result = np.zeros_like(z_max)
        print(
            f"[{self.audit_id}] 开始异常判定，距离维度数={len(dists)}，数值型={self.is_numeric}"
        )

        if len(self.sql_fields) == 1:
            if self.is_numeric:

                result[:, 0] = dists[0] > z_max[:, 0]
                result[:, 1] = dists[1] > z_max[:, 1]
                result[:, 2] = dists[2] > z_max[:, 2]
                result[:, 3] = dists[3] < z_min[:, 3]
                result[:, 4] = dists[4] > z_max[:, 4]

                result[:, 5] = (dists[5] > z_max[:, 5]) + (dists[5] < z_min[:, 5])
                result[:, 6] = (dists[6] > z_max[:, 6]) + (dists[6] < z_min[:, 6])
                result[:, 8] = (dists[8] > z_max[:, 8]) + (dists[8] < z_min[:, 8])
                result[:, 12] = (dists[12] > z_max[:, 12]) + (dists[12] < z_min[:, 12])
                result[:, 13] = (dists[13] > z_max[:, 13]) + (dists[13] < z_min[:, 13])
                result[:, 14] = (dists[14] > z_max[:, 14]) + (dists[14] < z_min[:, 14])
                result[:, 10] = (dists[10] > z_max[:, 10]) + (dists[10] < z_min[:, 10])
                result[:, 11] = (dists[11] > z_max[:, 11]) + (dists[11] < z_min[:, 11])
                result[:, 15] = (dists[15] > z_max[:, 15]) + (dists[15] < z_min[:, 15])
                result[:, 16] = (dists[16] > z_max[:, 16]) + (dists[16] < z_min[:, 16])

                result[:, 7] = (dists[7] > z_max[:, 7]) + (dists[7] < z_min[:, 7])
                result[:, 9] = (dists[9] > z_max[:, 9]) + (dists[9] < z_min[:, 9])

            else:

                result[:, 0] = dists[0] > z_max[:, 0]
                result[:, 1] = dists[1] > z_max[:, 1]
                result[:, 2] = dists[2] > z_max[:, 2]
                result[:, 3] = dists[3] < z_min[:, 3]
                result[:, 5] = dists[5] > z_max[:, 5]
                result[:, 6] = dists[6] > z_max[:, 6]
                result[:, 14] = dists[14] > z_max[:, 14]
                result[:, 15] = dists[15] > z_max[:, 15]
                result[:, 16] = dists[16] > z_max[:, 16]
                result[:, 17] = dists[17] < z_min[:, 17]
                result[:, 18] = dists[18] > z_max[:, 18]
                result[:, 19] = dists[19] > z_max[:, 19]

                result[:, 4] = (dists[4] > z_max[:, 4]) + (dists[4] < z_min[:, 4])
                result[:, 13] = (dists[13] > z_max[:, 13]) + (dists[13] < z_min[:, 13])
                result[:, 7] = (dists[7] > z_max[:, 7]) + (dists[7] < z_min[:, 7])
                result[:, 8] = (dists[8] > z_max[:, 8]) + (dists[8] < z_min[:, 8])
                result[:, 9] = (dists[9] > z_max[:, 9]) + (dists[9] < z_min[:, 9])
                result[:, 10] = (dists[10] > z_max[:, 10]) + (dists[10] < z_min[:, 10])
                result[:, 11] = (dists[11] > z_max[:, 11]) + (dists[11] < z_min[:, 11])
                result[:, 12] = (dists[12] > z_max[:, 12]) + (dists[12] < z_min[:, 12])
        else:
            result[:, 0] = dists[0] > z_max[:, 0]
            result[:, 1] = dists[1] > z_max[:, 1]
            result[:, 2] = (dists[2] > z_max[:, 2]) + (dists[2] < z_min[:, 2])

        print(f"[{self.audit_id}] 异常判定完成，异常指标数={np.sum(result)}")
        return result

    def diff_two_sets(self, covered_items: np.ndarray, new_items: np.ndarray) -> int:
        count = np.sum((new_items == 1) & (covered_items == 0))
        return count

    def update_pred_state(
        self, covered_items: np.ndarray, pred_state: np.ndarray
    ) -> np.ndarray:
        updated_pred_state = np.empty((len(self.scale_range), len(self.dist_class)))
        updated_pred_state.fill(-np.inf)

        for i in range(len(self.scale_range)):
            for j in range(len(self.dist_class)):
                if j not in self.removed_dist_idx:
                    updated_pred_state[i, j] = self.diff_two_sets(
                        covered_items, pred_state[:, i, j]
                    )

        return updated_pred_state

    def get_scale_dist_idx(self, idx: int) -> tuple[int, int]:
        scale_idx = int(idx / len(self.dist_class))
        dist_idx = int(idx % len(self.dist_class))
        return scale_idx, dist_idx

    def get_best_k_clause(
        self, pred_state: np.ndarray, budget: float
    ) -> List[tuple[int, int]]:
        pred_state_cpy = pred_state.copy()
        self.removed_dist_idx = []
        pred_state_cpy2 = pred_state_cpy.copy()

        if self.sel_metrics is not None:
            del_metrics = set(self.dist_class) - set(self.sel_metrics)
            for del_metric in del_metrics:
                del_idx = self.dist_class.index(del_metric)
                pred_state_cpy[:, :, del_idx] = -np.inf
                self.removed_dist_idx.append(del_idx)

        covered_items = np.zeros_like(pred_state_cpy[:, 0, 0])
        best_clause_set = []
        cost = 0.0

        for i in range(len(self.dist_class)):

            if i == 0:
                W = pred_state_cpy.sum(axis=0) / self.exp_preci_loss_arr
            else:
                W = (
                    self.update_pred_state(covered_items, pred_state_cpy)
                    / self.exp_preci_loss_arr
                )

            W_flat = W.flatten()
            W_sort_idx = np.argsort(-W_flat)

            if W_flat[W_sort_idx[0]] == 0:
                clause_covered_sum = pred_state_cpy2.sum(axis=0)
                m = np.argmax(clause_covered_sum)
                scale_idx, dist_idx = divmod(m, clause_covered_sum.shape[1])
                precision_loss = self.exp_preci_loss_arr[scale_idx, dist_idx]

                if precision_loss < budget:
                    total_covered = np.zeros_like(pred_state_cpy2[:, 0, 0])
                    for s_idx, d_idx in best_clause_set:
                        total_covered += pred_state_cpy2[:, s_idx, d_idx]
                    total_count = np.count_nonzero(total_covered)

                    if clause_covered_sum[scale_idx][dist_idx] > total_count:
                        best_clause_set = [(scale_idx, dist_idx)]
                return best_clause_set

            scale_idx, dist_idx = self.get_scale_dist_idx(W_sort_idx[0])
            precision_loss = self.exp_preci_loss_arr[scale_idx, dist_idx]

            if cost + precision_loss < budget:
                best_clause_set.append((scale_idx, dist_idx))
                cost += precision_loss
                covered_items = (
                    covered_items + pred_state_cpy[:, scale_idx, dist_idx]
                ) >= 1

            pred_state_cpy[:, :, dist_idx] = -np.inf
            self.removed_dist_idx.append(dist_idx)

        clause_covered_sum = pred_state_cpy2.sum(axis=0)
        m = np.argmax(clause_covered_sum)
        scale_idx, dist_idx = divmod(m, clause_covered_sum.shape[1])
        precision_loss = self.exp_preci_loss_arr[scale_idx, dist_idx]

        if precision_loss < budget:
            total_covered = np.zeros_like(pred_state_cpy2[:, 0, 0])
            for s_idx, d_idx in best_clause_set:
                total_covered += pred_state_cpy2[:, s_idx, d_idx]
            total_count = np.count_nonzero(total_covered)

            if clause_covered_sum[scale_idx][dist_idx] > total_count:
                best_clause_set = [(scale_idx, dist_idx)]

        return best_clause_set

    def get_best_clause_on_syn_data(
        self,
        df_list: List[pd.DataFrame],
        col: List[str],
        anomaly_dfs: pd.DataFrame,
    ) -> List[List[tuple[int, int]]]:
        mu = self.dist_cache[1 : self.total_days].mean(axis=0)
        sigma = self.dist_cache[1 : self.total_days].std(axis=0)

        sample_q = df_list[self.total_days - 2][col].dropna()

        num_syn = len(anomaly_dfs)
        y_pred = []
        for k in range(num_syn):

            sample_p = anomaly_dfs[k][col].dropna()
            if len(col) == 1:
                sample_p_series = (
                    sample_p.iloc[:, 0]
                    if isinstance(sample_p, pd.DataFrame)
                    else sample_p
                )
                sample_q_series = (
                    sample_q.iloc[:, 0]
                    if isinstance(sample_q, pd.DataFrame)
                    else sample_q
                )
                if self.is_numeric:
                    dists = comp_dist(sample_p_series, sample_q_series, dtype="numeric")
                else:
                    dists = comp_dist(
                        sample_p_series, sample_q_series, dtype="category"
                    )
            else:
                dists = comp_dist_multi_field(
                    sample_p, sample_q, self.cached_critical_field
                )

            dists = np.array(dists)
            if len(dists) < self.num_dist:
                dists = np.pad(dists, (0, self.num_dist - len(dists)), "constant")
            elif len(dists) > self.num_dist:
                dists = dists[: self.num_dist]

            y_pred_tmp = self.pred_result(dists, mu, sigma)
            y_pred.append(y_pred_tmp)

        best_clause_set_list = []
        for budget in self.budget_list:
            best_clause = self.get_best_k_clause(np.array(y_pred), budget)
            best_clause_set_list.append(best_clause)
            print(f"[{self.audit_id}] 预算{budget}下最优规则数：{len(best_clause)}")

        return best_clause_set_list

    def _inner_generate_core_rules(
        self,
        original_dfs: List[pd.DataFrame],
        key_fields: List[str],
        anomaly_dfs: pd.DataFrame,
    ) -> List[List[tuple[int, int]]]:

        print(f"[{self.audit_id}] 开始初始化统计参数")

        self.scale_range = np.arange(
            DEFAULT_PARAMS["SCALE_RANGE_START"],
            DEFAULT_PARAMS["SCALE_RANGE_END"],
            DEFAULT_PARAMS["SCALE_RANGE_STEP"],
        ).reshape(-1, 1)
        self.budget_list = DEFAULT_PARAMS["BUDGET_LIST"]

        expected_precision_norm = np.array(
            DEFAULT_PARAMS["EXPECTED_PRECISION_NORM_LIST"]
        )
        self.expected_preci_loss_norm = 2.0 * (1.0 - expected_precision_norm)
        self.expected_preci_loss_cheby = 1.0 / (self.scale_range.flatten() ** 2)
        self.expected_preci_loss_cantelli = 1.0 / (1 + self.scale_range.flatten() ** 2)

        loss_arr = []
        if len(key_fields) == 1:

            if self.is_numeric:

                self.dist_class = [
                    "EMD",
                    "JS_div",
                    "KL_div",
                    "KS_dist",
                    "Cohen_dist",
                    "Min",
                    "Max",
                    "Mean",
                    "Median",
                    "Count",
                    "Sum",
                    "Range",
                    "Skew",
                    "2-moment",
                    "3-moment",
                    "unique_ratio",
                    "complete_ratio",
                ]

                self.sel_metrics = [
                    "JS_div",
                    "Cohen_dist",
                    "Min",
                    "Median",
                    "Range",
                    "2-moment",
                    "unique_ratio",
                ]

                for metric in self.dist_class:
                    if metric in ["Count", "Mean"]:
                        loss_arr.append(self.expected_preci_loss_norm)
                    elif metric in ["EMD", "JS_div", "KL_div", "KS_dist", "Cohen_dist"]:
                        loss_arr.append(self.expected_preci_loss_cantelli)
                    else:
                        loss_arr.append(self.expected_preci_loss_cheby)
            else:

                self.dist_class = [
                    "L1",
                    "L-inf",
                    "Cosine",
                    "Chisquare",
                    "Count",
                    "JS_Div",
                    "KL_div",
                    "str_len",
                    "char_len",
                    "digit_len",
                    "punc_len",
                    "unique_ratio",
                    "complete_ratio",
                    "dist_val_count",
                    "pat_l_1",
                    "pat_l_inf",
                    "pat_cos",
                    "pat_p_val",
                    "pat_js_div",
                    "pat_kl_div",
                ]

                self.sel_metrics = [
                    "L-inf",
                    "JS_Div",
                    "unique_ratio",
                ]

                for metric in self.dist_class:
                    if metric in [
                        "Count",
                        "str_len",
                        "char_len",
                        "digit_len",
                        "punc_len",
                        "unique_ratio",
                        "complete_ratio",
                        "dist_val_count",
                    ]:
                        loss_arr.append(self.expected_preci_loss_norm)
                    else:
                        loss_arr.append(self.expected_preci_loss_cantelli)
        else:
            self.dist_class = ["MFD", "MFJ", "unique_ratio"]
            self.sel_metrics = ["MFD", "MFJ", "unique_ratio"]
            loss_arr.append(self.expected_preci_loss_cantelli)
            loss_arr.append(self.expected_preci_loss_cantelli)
            loss_arr.append(self.expected_preci_loss_cheby)

        self.num_dist = len(self.dist_class)
        self.exp_preci_loss_arr = np.array(loss_arr).T
        self.dist_cache = np.zeros((self.total_days, self.num_dist))

        self.dist_cache[: self.total_days - 1] = self.comp_hist_dist_cache(
            original_dfs, key_fields
        )

        best_clause_set_list = self.get_best_clause_on_syn_data(
            original_dfs, key_fields, anomaly_dfs
        )
        print(
            f"[{self.audit_id}] 核心规则生成完成，规则集数量={len(best_clause_set_list)}"
        )
        return best_clause_set_list

    def perform_comprehensive_python_analysis(
        self,
        original_dfs: List[pd.DataFrame],
        critical_field: str,
        sample_results: pd.DataFrame,
        rules: List[List[tuple[int, int]]],
        key_fields: List[str],
    ) -> List[bool]:

        print(
            f"[{self.audit_id}] 开始执行综合统计分析，待验证样本量={len(sample_results)}"
        )

        best_clause_set_list = rules
        mu = self.dist_cache[1 : self.total_days - 1].mean(axis=0)
        sigma = self.dist_cache[1 : self.total_days - 1].std(axis=0)

        target_fields = key_fields if key_fields else [critical_field]
        sample_p = sample_results[target_fields].dropna()
        sample_q = original_dfs[self.total_days - 2][target_fields].dropna()

        if len(target_fields) == 1:
            sample_p_series = (
                sample_p.iloc[:, 0] if isinstance(sample_p, pd.DataFrame) else sample_p
            )
            sample_q_series = (
                sample_q.iloc[:, 0] if isinstance(sample_q, pd.DataFrame) else sample_q
            )
            if self.is_numeric:
                dists = comp_dist(sample_p_series, sample_q_series, dtype="numeric")
            else:
                dists = comp_dist(sample_p_series, sample_q_series, dtype="category")
        else:
            dists = comp_dist_multi_field(
                sample_p, sample_q, self.cached_critical_field
            )

        y_pred_tmp = self.pred_result(dists, mu, sigma)

        res_list = []
        self.threshold_info = {}
        for budget_idx, best_clause_set in enumerate(best_clause_set_list):
            res = self.get_res_on_k_clause(np.array(y_pred_tmp), best_clause_set)
            res_list.append(res)

            dist_list = []
            dist_val_list = []
            scale_list = []
            sigma_list = []
            mu_list = []
            z_max_list = []
            z_min_list = []

            for scale_idx, dist_idx in best_clause_set:
                dist_list.append(self.dist_class[dist_idx])
                scale_list.append(self.scale_range.flatten()[scale_idx])
                sigma_list.append(sigma[dist_idx])
                mu_list.append(mu[dist_idx])
                dist_val_list.append(dists[dist_idx])

                z_max = (
                    mu[dist_idx]
                    + sigma[dist_idx] * self.scale_range.flatten()[scale_idx]
                )
                z_min = (
                    mu[dist_idx]
                    - sigma[dist_idx] * self.scale_range.flatten()[scale_idx]
                )
                z_max_list.append(z_max)
                z_min_list.append(z_min)

            self.threshold_info[budget_idx] = {
                "distributions": dist_list,
                "current_values": dist_val_list,
                "z_max_values": z_max_list,
                "z_min_values": z_min_list,
                "scale_factors": scale_list,
                "mu_values": mu_list,
                "sigma_values": sigma_list,
            }

        print(f"[{self.audit_id}] 综合统计分析完成，异常判定结果={res_list}")
        return res_list

    def get_res_on_k_clause(
        self, y_pred: np.ndarray, best_clause_set: List[tuple[int, int]]
    ) -> bool:
        res = False
        for scale_idx, dist_idx in best_clause_set:
            res = res or y_pred[scale_idx][dist_idx]
        return res

    def _generate_validation_feedback(self, llm_validation: List[bool]) -> str:
        num_detected = sum(1 for x in llm_validation if x == 1.0)
        num_total = len(llm_validation)
        detection_rate = num_detected / num_total if num_total > 0 else 0

        budget_info = ""
        if hasattr(self, "budget_list") and hasattr(self, "best_clause_set_list"):
            for i, (budget, clause_set) in enumerate(
                zip(self.budget_list, self.best_clause_set_list)
            ):
                if i >= len(llm_validation):
                    continue
                detection_status = (
                    "DETECTED" if llm_validation[i] == 1.0 else "NOT DETECTED"
                )

                rule_descs = []
                for scale_idx, dist_idx in clause_set:
                    scale_val = (
                        self.scale_range.flatten()[scale_idx]
                        if hasattr(self, "scale_range")
                        else "unknown"
                    )
                    dist_name = (
                        self.dist_class[dist_idx]
                        if hasattr(self, "dist_class")
                        else f"metric_{dist_idx}"
                    )
                    rule_descs.append(f"{dist_name}(scale={scale_val})")
                rules_str = " + ".join(rule_descs) if rule_descs else "no rule"

                threshold_str = ""
                if (
                    i in self.threshold_info
                    and self.threshold_info[i]["current_values"]
                ):
                    details = []
                    for j, (dist, curr_val, z_max, z_min, z_mu, z_sigma) in enumerate(
                        zip(
                            self.threshold_info[i]["distributions"],
                            self.threshold_info[i]["current_values"],
                            self.threshold_info[i]["z_max_values"],
                            self.threshold_info[i]["z_min_values"],
                            self.threshold_info[i]["mu_values"],
                            self.threshold_info[i]["sigma_values"],
                        )
                    ):
                        details.append(
                            f"{dist}: current={curr_val:.4f}, range=[{z_min:.4f}, {z_max:.4f}], mu={z_mu:.4f}, sigma={z_sigma:.10f}"
                        )
                    threshold_str = ", " + ", ".join(details)

                budget_info += f"\n- Budget {budget}: {rules_str}{threshold_str} → {detection_status}"

        feedback = f"""Validation Results Summary:
- Detection Rate: {detection_rate:.1%} ({num_detected}/{num_total} budget levels passed)
- Threshold: Minimum {self.anomaly_threshold} out of {num_total} budget levels required to detect anomalies

Detailed Results:{budget_info}"""

        return feedback

    def generate_rules(self) -> List[List[tuple[int, int]]]:
        print(f"\n===== [{self.audit_id}] 开始全流程规则生成 =====")

        sampling_info = self.generate_credit_card_sampling_queries()
        print(f"[{self.audit_id}] 抽样配置：{sampling_info}")

        oracle_query = sampling_info.get("Oracle", "").replace(";", "").strip()
        self.is_numeric = sampling_info.get("Numeric", True)
        critical_field = sampling_info.get("MostCriticalField")
        key_fields = sampling_info.get("KeyFields", [])
        anomaly_logic = sampling_info.get("AnomalyLogic", "distribution_shift")

        if not key_fields:
            field_str = "*"
        else:
            field_str = ", ".join(key_fields)

        table_name = self.dataset_config.data_info["dataset_info"]["table_name"]
        sample_num = self.dataset_config.data_info["dataset_info"]["sample_num"]
        rownum_limit = self.len_per_day

        oracle_query = (
            f"SELECT {field_str} " f"FROM {table_name} " "ORDER BY DBMS_RANDOM.VALUE"
        )

        print(f"优化的抽样SQL：{oracle_query}")

        original_dfs = self.execute_sampling_query(
            query=oracle_query, len_per_day=self.len_per_day, total_days=self.total_days
        )

        actual_critical = next(
            (
                c
                for c in original_dfs[-2].columns
                if c.lower() == critical_field.lower()
            ),
            critical_field,
        )
        print(f"[{self.audit_id}] 实际匹配关键字段：{actual_critical}")
        self.cached_critical_field = actual_critical

        anomaly_df = self._generate_anomaly_samples(
            original_dfs[-2].copy(), anomaly_logic, key_fields, actual_critical
        )

        rules = self._inner_generate_core_rules(original_dfs, key_fields, anomaly_df)
        print(rules)

        self.cached_original_dfs = original_dfs
        self.cached_rules = rules
        self.best_clause_set_list = rules
        self.cached_key_fields = key_fields

        print(f"===== [{self.audit_id}] 规则生成完成，已缓存核心数据 =====")
        return rules

    def validate_with_cached_rules(
        self, sample_results: pd.DataFrame
    ) -> Dict[str, Any]:
        print(f"\n===== [{self.audit_id}] 开始缓存验证 =====")
        try:

            cache_check = [
                self.cached_original_dfs,
                self.cached_rules,
                self.cached_critical_field,
                self.cached_key_fields,
            ]
            if None in cache_check:
                error_msg = "Cache not ready, please run full generation first"
                print(f"[{self.audit_id}] 缓存未就绪：{error_msg}")
                return {"anomaly": False, "error": error_msg}

            original_dfs = self.cached_original_dfs
            rules = self.cached_rules
            critical_field = self.cached_critical_field
            key_fields = self.cached_key_fields
            print(
                f"[{self.audit_id}] 读取缓存：历史数据{len(original_dfs)}天，规则数{len(rules)}"
            )

            sample_results.columns = sample_results.columns.str.lower()

            numeric_fields = [
                field.lower()
                for field in DEFAULT_PARAMS["NUMERIC_FIELDS"][
                    self.dataset_config.dataset
                ]
            ]
            print(
                f"[{self.audit_id}] NUMERIC_FIELDS: {DEFAULT_PARAMS['NUMERIC_FIELDS'][self.dataset_config.dataset]}"
            )
            print(f"[{self.audit_id}] numeric_fields (lower): {numeric_fields}")

            if "" in sample_results.columns:
                print(f"[{self.audit_id}] 警告：发现空列名！")

                sample_results = sample_results.loc[:, sample_results.columns != ""]

            time_fields = []

            for col in sample_results.columns:

                if col not in numeric_fields:

                    sample_results[col] = sample_results[col].astype(str)
                if (
                    col.lower()
                    in DEFAULT_PARAMS["DATE_FIELDS"][self.dataset_config.dataset]
                ):
                    time_fields.append(col)

                if sample_results[col].dtype in ["int64", "float64"]:

                    fill_val = 0
                else:

                    fill_val = "null"
                sample_results[col] = sample_results[col].fillna(fill_val)

            if time_fields:
                sample_results = self.convert_time_fields_to_timestamp(
                    sample_results, time_fields
                )

            statistical_results = self.perform_comprehensive_python_analysis(
                original_dfs=original_dfs,
                critical_field=critical_field,
                sample_results=sample_results,
                rules=rules,
                key_fields=key_fields,
            )

            detected_count = sum(1 for x in statistical_results if x == 1.0)
            is_anomaly = detected_count >= self.anomaly_threshold
            print(self.cached_rules)
            print(
                f"[{self.audit_id}] 验证完成：异常规则数={detected_count}，阈值={self.anomaly_threshold}，判定异常={is_anomaly}"
            )

            feedback = self._generate_validation_feedback(statistical_results)
            print(feedback)

            if is_anomaly:
                return {"valid": True, "anomaly": True, "error": None}
            else:
                feedback = self._generate_validation_feedback(statistical_results)
                return {
                    "valid": True,
                    "anomaly": False,
                    "error": f"The SQL query did not pass the enhanced validation. {feedback}",
                }

        except Exception as e:
            error_msg = f"validate_with_cached_rules error: {str(e)}"
            print(f"[{self.audit_id}] 验证失败：{error_msg}")
            return {"valid": True, "anomaly": False, "error": error_msg}

    def __del__(self):
        if hasattr(self, "connection") and self.connection:
            try:
                self.connection.close()
                print(f"[{self.audit_id}] 数据库连接已关闭")
            except:
                pass
