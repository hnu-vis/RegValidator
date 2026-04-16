import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency
from scipy.special import rel_entr
from scipy.stats import wasserstein_distance
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings("ignore")  


def multi_field_diff_score(pred_anomaly_df, full_df):
    def preprocess_for_diff(df):
        num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        df_processed = df.copy()
        
        df_processed[num_cols] = df_processed[num_cols].fillna(
            full_df[num_cols].mean() if not full_df[num_cols].empty else 0
        )
        df_processed[cat_cols] = df_processed[cat_cols].fillna("Unknown")
        return df_processed, num_cols, cat_cols

    pred_processed, num_cols, cat_cols = preprocess_for_diff(pred_anomaly_df)
    full_processed, _, _ = preprocess_for_diff(full_df)

    field_scores = {}
    field_raw_stats = {}

    
    for col in num_cols:
        try:
            ks_stat, ks_p = ks_2samp(pred_processed[col], full_processed[col])
            field_scores[col] = round(ks_stat, 4)
            field_raw_stats[col] = {
                "type": "numeric",
                "ks_stat": round(ks_stat, 4),
                "p_value": round(ks_p, 4),
            }
        except Exception as e:
            field_scores[col] = 0.0
            field_raw_stats[col] = {"type": "numeric", "error": str(e)}

    
    for col in cat_cols:
        try:
            pred_freq = pred_processed[col].value_counts(normalize=True)
            full_freq = full_processed[col].value_counts(normalize=True)
            all_cats = list(set(pred_freq.index) | set(full_freq.index))
            if not all_cats:  
                field_scores[col] = 0.0
                field_raw_stats[col] = {
                    "type": "categorical",
                    "skip_reason": "no valid categories",
                }
                continue

            pred_freq = pred_freq.reindex(all_cats, fill_value=0)
            full_freq = full_freq.reindex(all_cats, fill_value=0)
            base_n = len(full_processed)
            contingency_table = np.array(
                [pred_freq.values * base_n, full_freq.values * base_n]
            ).astype(int)

            
            expected = chi2_contingency(contingency_table)[3]
            valid_cells = (expected >= 5).sum()
            total_cells = expected.size
            if valid_cells / total_cells < 0.8:
                field_scores[col] = 0.0
                field_raw_stats[col] = {
                    "type": "categorical",
                    "skip_reason": "expected cells <80% valid",
                }
                continue

            chi2_stat, chi2_p, dof, _ = chi2_contingency(contingency_table)
            diff_degree = 1 - chi2_p
            field_scores[col] = round(diff_degree, 4)
            field_raw_stats[col] = {
                "type": "categorical",
                "chi2_stat": round(chi2_stat, 4),
                "p_value": round(chi2_p, 4),
                "dof": dof,
            }
        except Exception as e:
            field_scores[col] = 0.0
            field_raw_stats[col] = {"type": "categorical", "error": str(e)}

    valid_scores = list(field_scores.values())
    overall_score = round(np.mean(valid_scores), 4) if valid_scores else 0.0

    result = {
        "field_scores": field_scores,
        "field_raw_stats": field_raw_stats,
        "overall_diff_score": overall_score,
        "valid_field_count": len(valid_scores),
    }
    return result


def js_divergence(p, q):
    p = np.array(p, dtype=np.float64) + 1e-8
    q = np.array(q, dtype=np.float64) + 1e-8
    m = 0.5 * (p + q)
    kl_pm = np.sum(rel_entr(p, m))
    kl_qm = np.sum(rel_entr(q, m))
    js = 0.5 * (kl_pm + kl_qm)
    js_norm = js / np.log(2)
    return js_norm


def multi_field_js_score(pred_anomaly_df, full_df, num_bins=5):
    def preprocess_for_js(df):
        num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        df_processed = df.copy()
        
        df_processed[num_cols] = df_processed[num_cols].fillna(
            full_df[num_cols].mean() if not full_df[num_cols].empty else 0
        )
        df_processed[cat_cols] = df_processed[cat_cols].fillna("Unknown")
        
        for col in num_cols:
            try:
                bins = pd.qcut(
                    full_df[col], q=num_bins, duplicates="drop", retbins=True
                )[1]
                df_processed[col] = pd.cut(
                    df_processed[col], bins=bins, labels=False, include_lowest=True
                )
            except Exception:
                df_processed[col] = 0  
        return df_processed, num_cols, cat_cols

    pred_processed, num_cols, cat_cols = preprocess_for_js(pred_anomaly_df)
    full_processed, _, _ = preprocess_for_js(full_df)
    all_cols = num_cols + cat_cols

    field_js_scores = {}

    for col in all_cols:
        try:
            pred_dist = pred_processed[col].value_counts(normalize=True).sort_index()
            full_dist = full_processed[col].value_counts(normalize=True).sort_index()
            all_bins = list(set(pred_dist.index) | set(full_dist.index))
            if not all_bins:  
                field_js_scores[col] = 0.0
                continue
            pred_dist = pred_dist.reindex(all_bins, fill_value=0)
            full_dist = full_dist.reindex(all_bins, fill_value=0)
            js = js_divergence(pred_dist.values, full_dist.values)
            field_js_scores[col] = round(js, 4)
        except Exception as e:
            field_js_scores[col] = 0.0

    valid_js_scores = list(field_js_scores.values())
    overall_js_score = round(np.mean(valid_js_scores), 4) if valid_js_scores else 0.0

    return {
        "field_js_scores": field_js_scores,
        "overall_js_score": overall_js_score,
        "valid_field_count": len(valid_js_scores),
    }


def kl_divergence(p, q):
    p = np.array(p, dtype=np.float64) + 1e-8
    q = np.array(q, dtype=np.float64) + 1e-8
    kl = np.sum(rel_entr(p, q))
    max_kl = np.log(len(p)) if len(p) > 0 else 1.0
    kl_norm = kl / max_kl if max_kl > 0 else 0.0
    return np.clip(kl_norm, 0, 1)


def multi_field_kl_score(pred_anomaly_df, full_df, num_bins=5):
    def preprocess_for_kl(df):
        num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        df_processed = df.copy()
        df_processed[num_cols] = df_processed[num_cols].fillna(
            full_df[num_cols].mean() if not full_df[num_cols].empty else 0
        )
        df_processed[cat_cols] = df_processed[cat_cols].fillna("Unknown")
        for col in num_cols:
            try:
                bins = pd.qcut(
                    full_df[col], q=num_bins, duplicates="drop", retbins=True
                )[1]
                df_processed[col] = pd.cut(
                    df_processed[col], bins=bins, labels=False, include_lowest=True
                )
            except Exception:
                df_processed[col] = 0
        return df_processed, num_cols, cat_cols

    pred_processed, num_cols, cat_cols = preprocess_for_kl(pred_anomaly_df)
    full_processed, _, _ = preprocess_for_kl(full_df)
    all_cols = num_cols + cat_cols

    field_kl_scores = {}

    for col in all_cols:
        try:
            pred_dist = pred_processed[col].value_counts(normalize=True).sort_index()
            full_dist = full_processed[col].value_counts(normalize=True).sort_index()
            all_bins = list(set(pred_dist.index) | set(full_dist.index))
            if not all_bins:
                field_kl_scores[col] = 0.0
                continue
            pred_dist = pred_dist.reindex(all_bins, fill_value=0).values
            full_dist = full_dist.reindex(all_bins, fill_value=0).values
            kl_pq = kl_divergence(pred_dist, full_dist)
            kl_qp = kl_divergence(full_dist, pred_dist)
            kl_avg = (kl_pq + kl_qp) / 2
            field_kl_scores[col] = round(kl_avg, 4)
        except Exception as e:
            field_kl_scores[col] = 0.0

    valid_scores = list(field_kl_scores.values())
    overall_kl_score = round(np.mean(valid_scores), 4) if valid_scores else 0.0

    return {
        "field_kl_scores": field_kl_scores,
        "overall_kl_score": overall_kl_score,
        "valid_field_count": len(valid_scores),
    }
