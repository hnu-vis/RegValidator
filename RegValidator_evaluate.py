import pandas as pd
import os
import re
import math
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from natsort import natsorted


def evaluate_calculate(
    ideas=[],
    save_path="",
    dataset_path="",
    fraud_field_name="",
    sample_id_field="",
    rule_gen_all=None,
    scores=[0.5, 0.3, 0.2],
):
    print(ideas)

    try:
        df_full = pd.read_csv(dataset_path)
        df_full_num = len(df_full)

        df_full.columns = df_full.columns.str.lower()
        df_full_cols_lower = df_full.columns.tolist()

        fraud_field_name = fraud_field_name.lower()
        sample_id_field = sample_id_field.lower()
        if fraud_field_name not in df_full_cols_lower:
            raise ValueError(
                f"Dataset file does not have fraud label column: {fraud_field_name}"
            )

        if sample_id_field not in df_full_cols_lower:
            raise ValueError(
                f"Dataset file does not have sample ID column: {sample_id_field}"
            )

        fraud_values = df_full[fraud_field_name]
        unique_values = fraud_values.unique()
        print(f"欺诈标签字段 '{fraud_field_name}' 的独特值: {unique_values}")

        if set(unique_values).issubset({"yes", "no", "Yes", "No", "YES", "NO", 0, 1}):

            fraud_values_str = fraud_values.astype(str).str.lower()

            value_mapping = {"yes": 1, "no": 0, "1": 1, "0": 0}

            df_full[fraud_field_name] = fraud_values_str.map(value_mapping)

            df_full[fraud_field_name] = pd.to_numeric(
                df_full[fraud_field_name], errors="coerce"
            )

            converted_unique = df_full[fraud_field_name].dropna().unique()
            print(f"转换后欺诈标签字段的独特值: {converted_unique}")

            if df_full[fraud_field_name].isna().any():
                invalid_count = df_full[fraud_field_name].isna().sum()
                print(f"警告: 有 {invalid_count} 条记录的欺诈标签值无法转换为0/1")

    except Exception as e:
        print(f"Error reading dataset file: {e}")
        return None

    true_labels = df_full.set_index(sample_id_field)[fraud_field_name]
    true_fraud_ids = set(true_labels[true_labels == 1].index.astype(str))
    k_value = len(true_fraud_ids)
    print(f"Number of True Fraud Samples (K for Top-K): {k_value}")

    sample_prediction_counts = {}
    file_evaluation_results = []

    for filename in natsorted(os.listdir(save_path)):
        file_path = os.path.join(save_path, filename)
        if (
            os.path.isfile(file_path)
            and filename.endswith(".csv")
            and not filename.endswith("summary.csv")
            and not filename.endswith("predictions.csv")
        ):
            print()
            print(filename)
            try:
                df = pd.read_csv(file_path)
                cols_lower = [col.lower() for col in df.columns]

                if sample_id_field.lower() not in cols_lower:
                    print(
                        f"Warning: No sample ID column '{sample_id_field}' found in {filename}. Skipping."
                    )
                    file_eval_result = {
                        "filename": filename,
                        "sample_count": 0,
                        "precision": 0,
                        "recall": 0,
                        "f1_score": 0,
                        "true_positives": 0,
                        "false_positives": 0,
                        "validation": "file_error",
                    }
                    file_evaluation_results.append(file_eval_result)
                    continue

                actual_sample_id_col = df.columns[
                    [col.lower() for col in df.columns].index(sample_id_field.lower())
                ]

                samples_in_file = (
                    df[actual_sample_id_col].dropna().astype(str).str.strip()
                )

                num_match = re.search(r"(\d+)", filename)
                num = (int(num_match.group(1)) - 1) % 3
                sql_num = math.ceil(int(num_match.group(1)))

                if "strict" in filename:
                    level = "strict"
                    num = 0
                elif "loose" in filename:
                    level = "loose"
                    num = 2
                else:
                    level = "moderate"
                    num = 1

                rule_gen = None
                for rule in rule_gen_all:
                    if rule.audit_id == sql_num:
                        rule_gen = rule
                if rule_gen == None:
                    continue

                if df.empty:
                    validation_result = {
                        "audit_id": sql_num,
                        "valid": False,
                        "anomaly": False,
                        "error": "The result of the ORACLE query is null.",
                    }
                else:
                    validation_result = rule_gen.validate_with_cached_rules(
                        sample_results=df
                    )

                matched_idea = next(
                    (idea for idea in ideas if idea["audit_id"] == sql_num), None
                )
                sql = matched_idea["query"][level].lower()
                print(sql)
                sql_fields = []
                for field in rule_gen.sql_fields:
                    if field.lower() in sql:
                        sql_fields.append(field)

                file_eval_result = evaluate_single_file(
                    df,
                    df_full,
                    fraud_field_name,
                    sample_id_field,
                    filename,
                )

                max_num = int(df_full_num * (num + 2) * 0.2)
                min_num = int(df_full_num * (num + 1) * 0.001)
                if (
                    file_eval_result["sample_count"] > max_num
                    or file_eval_result["sample_count"] < min_num
                ):
                    file_eval_result["validation"] = "num_error"
                elif not validation_result["anomaly"]:
                    file_eval_result["validation"] = "valid_false"
                else:
                    file_eval_result["validation"] = "true"
                file_evaluation_results.append(file_eval_result)

                if file_eval_result["validation"] == "true":
                    score = scores[num]

                elif file_eval_result["validation"] == "valid_false":

                    score = scores[num] * 0.5
                else:
                    score = scores[num] * 0.1

                print(filename, " ", score)

                for sample_id in samples_in_file:
                    if sample_id:
                        sample_prediction_counts[sample_id] = (
                            sample_prediction_counts.get(sample_id, 0) + score
                        )

            except Exception as e:
                file_eval_result = {
                    "filename": filename,
                    "sample_count": 0,
                    "precision": 0,
                    "recall": 0,
                    "f1_score": 0,
                    "true_positives": 0,
                    "false_positives": 0,
                    "validation": "file_error",
                }
                file_evaluation_results.append(file_eval_result)
                print(f"Error reading {filename}: {e}")

    print("\n--- Individual File Evaluation Results ---")
    for result in file_evaluation_results:
        print(
            f"File: {result['filename']}  Precision: {result['precision']:.4f}  Recall: {result['recall']:.4f}  F1 Score: {result['f1_score']:.4f}  Samples: {result['sample_count']}  Valid: {result['validation']}"
        )
        print("")

    if len(sample_prediction_counts) == 0:
        print("No predictions found. Cannot calculate metrics.")
        return None

    all_sample_ids = set(df_full[sample_id_field].astype(str))
    anomaly_scores = {
        sid: sample_prediction_counts.get(sid, 0) for sid in all_sample_ids
    }

    predicted_fraud_ids = set()
    predicted_fraud_providers = set()
    auc_roc = 0.0
    precision = 0.0
    recall = 0.0
    f1 = 0.0

    predicted_fraud_ids = set()
    predicted_fraud_providers = set()
    auc_roc = 0.0
    precision = 0.0
    recall = 0.0
    f1 = 0.0

    try:

        if "healthcare" in dataset_path:
            print("\n--- Healthcare Dataset: Provider-level Evaluation ---")

            provider_field = "provider"

            topk = k_value
            sorted_scores = sorted(
                anomaly_scores.items(), key=lambda x: x[1], reverse=True
            )

            current_score = None
            last_score = sorted_scores[-1][1] if sorted_scores else 0.0
            count_in_topk = 0
            for sid, score in sorted_scores:
                if score > last_score:
                    if count_in_topk < topk:
                        predicted_fraud_ids.add(sid)
                        current_score = score
                        count_in_topk += 1
                    elif score == current_score:
                        predicted_fraud_ids.add(sid)
                    else:
                        break
            print(
                f"Row-level prediction: topk={topk}, predicted {len(predicted_fraud_ids)} fraud samples"
            )

            df_provider_eval = df_full[
                [sample_id_field, provider_field, fraud_field_name]
            ].copy()
            df_provider_eval[sample_id_field] = df_provider_eval[
                sample_id_field
            ].astype(str)

            df_provider_eval["row_anomaly_score"] = df_provider_eval[
                sample_id_field
            ].map(anomaly_scores)
            df_provider_eval["row_anomaly_score"] = df_provider_eval[
                "row_anomaly_score"
            ].fillna(0.0)

            df_provider_eval["row_is_pred_fraud"] = (
                df_provider_eval[sample_id_field].isin(predicted_fraud_ids).astype(int)
            )

            provider_agg = (
                df_provider_eval.groupby(provider_field)
                .agg(
                    true_label=(fraud_field_name, "max"),
                    total_rows=(sample_id_field, "count"),
                    pred_fraud_rows=("row_is_pred_fraud", "sum"),
                    avg_row_score=("row_anomaly_score", "mean"),
                )
                .reset_index()
            )

            provider_agg["provider_anomaly_score"] = (
                provider_agg["pred_fraud_rows"] / provider_agg["total_rows"]
            )

            provider_agg["provider_anomaly_score"] = provider_agg[
                "provider_anomaly_score"
            ].fillna(0.0)

            true_fraud_providers = provider_agg[provider_agg["true_label"] == 1][
                provider_field
            ].tolist()
            top_k_provider = len(true_fraud_providers)
            print(f"Number of True Fraud Providers (Top-K): {top_k_provider}")

            provider_score_list = [
                (row[provider_field], row["provider_anomaly_score"])
                for _, row in provider_agg.sort_values(
                    "provider_anomaly_score", ascending=False
                ).iterrows()
            ]

            predicted_fraud_providers = set()
            current_provider_score = None
            last_provider_score = (
                provider_score_list[-1][1] if provider_score_list else 0.0
            )
            count_in_topk_provider = 0

            for provider, score in provider_score_list:
                if score > last_provider_score:
                    if count_in_topk_provider < top_k_provider:
                        predicted_fraud_providers.add(provider)
                        current_provider_score = score
                        count_in_topk_provider += 1
                    elif score == current_provider_score:
                        predicted_fraud_providers.add(provider)
                    else:
                        break

            provider_list = provider_agg[provider_field].tolist()

            y_true_provider = [
                1 if p in true_fraud_providers else 0 for p in provider_list
            ]

            y_scores_provider = [
                provider_agg[provider_agg[provider_field] == p][
                    "provider_anomaly_score"
                ].values[0]
                for p in provider_list
            ]

            y_pred_provider = [
                1 if p in predicted_fraud_providers else 0 for p in provider_list
            ]

            auc_roc = roc_auc_score(y_true_provider, y_scores_provider)
            precision = precision_score(
                y_true_provider, y_pred_provider, zero_division=0
            )
            recall = recall_score(y_true_provider, y_pred_provider, zero_division=0)
            f1 = f1_score(y_true_provider, y_pred_provider, zero_division=0)

            print(f"Total Providers: {len(provider_agg)}")
            print(f"True Fraud Providers: {len(true_fraud_providers)}")
            print(f"Predicted Fraud Providers: {len(predicted_fraud_providers)}")

        else:

            topk = k_value
            sorted_scores = sorted(
                anomaly_scores.items(), key=lambda x: x[1], reverse=True
            )

            predicted_fraud_ids = set()
            current_score = None
            last_score = sorted_scores[-1][1] if sorted_scores else 0.0
            count_in_topk = 0

            for sid, score in sorted_scores:
                if score > last_score:
                    if count_in_topk < topk:
                        predicted_fraud_ids.add(sid)
                        current_score = score
                        count_in_topk += 1
                    elif score == current_score:
                        predicted_fraud_ids.add(sid)
                    else:
                        break

            print(
                f"Using true fraud count as topk={topk}, predicted {len(predicted_fraud_ids)} fraud samples"
            )

            y_true = [1 if sid in true_fraud_ids else 0 for sid in all_sample_ids]
            y_pred = [1 if sid in predicted_fraud_ids else 0 for sid in all_sample_ids]
            y_scores = [anomaly_scores[sid] for sid in all_sample_ids]

            auc_roc = roc_auc_score(y_true, y_scores)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

    except Exception as e:
        print(f"Error calculating metrics: {e}")
        return None

    try:

        df_result = df_full.copy()

        df_result[sample_id_field] = df_result[sample_id_field].astype(str)

        df_result["anomaly_score"] = df_result[sample_id_field].map(anomaly_scores)

        df_result["anomaly_score"] = df_result["anomaly_score"].fillna(0.0)

        df_result["pred_label"] = df_result[sample_id_field].apply(
            lambda x: 1 if x in predicted_fraud_ids else 0
        )

        df_result.rename(columns={fraud_field_name: "true_label"}, inplace=True)

        save_file_path = os.path.join(save_path, "full_results_with_predictions.csv")

        os.makedirs(os.path.dirname(save_file_path), exist_ok=True)

        df_result.to_csv(save_file_path, index=False, encoding="utf-8")
        print(f"\n✅ 完整结果已保存至: {save_file_path}")
        print(
            f"   包含字段：原始数据所有列 + true_label（真实标签） + anomaly_score（异常分数） + pred_label（预测标签）"
        )
    except Exception as e:
        print(f"❌ 保存结果失败: {e}")

    print("\n--- Overall Evaluation Results ---")
    print(f"AUC-ROC: {auc_roc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    predicted_fraud_count = (
        len(predicted_fraud_providers)
        if "healthcare" in dataset_path
        else len(predicted_fraud_ids)
    )

    return {
        "overall": {
            "auc_roc": auc_roc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "predicted_fraud_count": predicted_fraud_count,
        },
        "individual_files": file_evaluation_results,
    }


def evaluate_single_file(
    df, df_full, fraud_field_name, sample_id_field, filename
):
    try:
        df_file = df
        cols_lower = [col.lower() for col in df_file.columns]

        if sample_id_field.lower() not in cols_lower:
            return {
                "filename": filename,
                "sample_count": 0,
                "precision": 0,
                "recall": 0,
                "f1_score": 0,
                "true_positives": 0,
                "false_positives": 0,
            }

        actual_sample_id_col = df_file.columns[
            [col.lower() for col in df_file.columns].index(sample_id_field.lower())
        ]

        samples_in_file = df_file[actual_sample_id_col].dropna().astype(str).str.strip()
        sample_count = len(samples_in_file)

        if sample_count == 0:
            return {
                "filename": filename,
                "sample_count": 0,
                "precision": 0,
                "recall": 0,
                "f1_score": 0,
                "true_positives": 0,
                "false_positives": 0,
            }
    except Exception as e:
        print(f"Error reading single file {filename}: {e}")
        return {
            "filename": filename,
            "sample_count": 0,
            "precision": 0,
            "recall": 0,
            "f1_score": 0,
            "true_positives": 0,
            "false_positives": 0,
        }

    try:
        true_labels = df_full.set_index(sample_id_field)[fraud_field_name]
        true_fraud_ids = set(true_labels[true_labels == 1].index.astype(str))
    except Exception as e:
        print(f"Error reading dataset for single file evaluation: {e}")
        return {
            "filename": filename,
            "sample_count": sample_count,
            "precision": 0,
            "recall": 0,
            "f1_score": 0,
            "true_positives": 0,
            "false_positives": 0,
        }

    predicted_fraud_ids = set(samples_in_file)

    true_positives = len(predicted_fraud_ids & true_fraud_ids)
    false_positives = len(predicted_fraud_ids - true_fraud_ids)

    precision = (
        true_positives / len(predicted_fraud_ids) if len(predicted_fraud_ids) > 0 else 0
    )
    recall = true_positives / len(true_fraud_ids) if len(true_fraud_ids) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    return {
        "filename": filename,
        "sample_count": sample_count,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
    }