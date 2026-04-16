from scipy.spatial.distance import jensenshannon, minkowski, chebyshev, cosine
from scipy.stats import (
    wasserstein_distance,
    chi2_contingency,
    ks_2samp,
    entropy,
    moment,
    skew,
    pearsonr,
)
import pandas as pd
import numpy as np
import string
from agents.multi_field_diff_score import multi_field_diff_score, multi_field_js_score


_freq_cache = {}


def clear_freq_cache():
    global _freq_cache
    _freq_cache = {}


def _fast_match_idx(unique_target, values_to_match):

    idx_map = {val: idx for idx, val in enumerate(unique_target)}

    idx_arr = np.array([idx_map.get(val, -1) for val in values_to_match])
    return idx_arr


def comp_string_len_vectorized(sample):
    sample = sample.astype(str)
    return sample.str.len().fillna(0).astype(int)


def comp_char_len_vectorized(sample):
    sample = sample.astype(str)

    return sample.str.count(r"[a-zA-Z]").fillna(0).astype(int)


def comp_digit_len_vectorized(sample):
    sample = sample.astype(str)
    return sample.str.count(r"\d").fillna(0).astype(int)


def comp_punc_len_vectorized(sample):
    sample = sample.astype(str)

    return sample.str.count(r"[^a-zA-Z0-9]").fillna(0).astype(int)


def convert_freq_for_two_samples(sample_p, sample_q, use_cache=True):
    if use_cache:

        key_p = hash(sample_p.values.tobytes()) if len(sample_p) > 0 else 0
        key_q = hash(sample_q.values.tobytes()) if len(sample_q) > 0 else 0
        key = (key_p, key_q)
        if key in _freq_cache:
            return _freq_cache[key]

    sample_p = sample_p.astype(str)
    sample_q = sample_q.astype(str)

    unique_p = sample_p.unique()
    unique_q = sample_q.unique()

    unique_combined = np.union1d(unique_p, unique_q)

    counts_p = sample_p.value_counts()
    counts_q = sample_q.value_counts()

    idx_map_combined = {val: idx for idx, val in enumerate(unique_combined)}

    combined_counts_p = np.zeros(len(unique_combined), dtype=np.int64)
    combined_counts_q = np.zeros(len(unique_combined), dtype=np.int64)

    for val, cnt in counts_p.items():
        if val in idx_map_combined:
            combined_counts_p[idx_map_combined[val]] = cnt
    for val, cnt in counts_q.items():
        if val in idx_map_combined:
            combined_counts_q[idx_map_combined[val]] = cnt

    len_p = len(sample_p) if len(sample_p) > 0 else 1
    len_q = len(sample_q) if len(sample_q) > 0 else 1
    combined_frequencies_p = combined_counts_p / len_p
    combined_frequencies_q = combined_counts_q / len_q

    result = (
        combined_frequencies_p,
        combined_frequencies_q,
        combined_counts_p,
        combined_counts_q,
        unique_combined,
    )
    if use_cache:
        _freq_cache[key] = result

    return result


def comp_cat_kl_div(sample_p, sample_q):

    combined_frequencies_p, combined_frequencies_q, _, _, _ = (
        convert_freq_for_two_samples(sample_p, sample_q)
    )

    combined_frequencies_p = combined_frequencies_p + 1e-8
    combined_frequencies_q = combined_frequencies_q + 1e-8

    return entropy(combined_frequencies_p, combined_frequencies_q)


def comp_cat_chisq(sample_p, sample_q):
    _, _, combined_counts_p, combined_counts_q, _ = convert_freq_for_two_samples(
        sample_p, sample_q
    )

    combined_counts_p = combined_counts_p + 1
    combined_counts_q = combined_counts_q + 1

    obs = np.vstack((combined_counts_p, combined_counts_q))
    chi2, chi2_p_val, _, _ = chi2_contingency(obs)
    return chi2, chi2_p_val


def compute_probs(data, n=10):
    data = data.dropna()
    if len(data) == 0:
        return np.array([]), np.array([])

    bins = pd.cut(data, bins=n, include_lowest=True)
    counts = bins.value_counts().sort_index()
    p = counts / len(data)
    return bins.cat.categories.values, p.values


def support_intersection(p, q):
    sup_int = list(filter(lambda x: (x[0] != 0) & (x[1] != 0), zip(p, q)))
    return sup_int


def get_probs(list_of_tuples):
    p = np.array([p[0] for p in list_of_tuples])
    q = np.array([p[1] for p in list_of_tuples])
    return p, q


def kl_divergence(p, q):

    p = np.clip(p, 1e-10, 1)
    q = np.clip(q, 1e-10, 1)
    return np.sum(p * np.log(p / q))


def js_divergence(p, q):
    m = (1.0 / 2.0) * (p + q)
    return (1.0 / 2.0) * kl_divergence(p, m) + (1.0 / 2.0) * kl_divergence(q, m)


def compute_kl_divergence(train_sample, test_sample, n_bins=10):
    e, p = compute_probs(train_sample, n=n_bins)
    _, q = (
        compute_probs(test_sample, n=e) if len(e) > 0 else (np.array([]), np.array([]))
    )

    list_of_tuples = support_intersection(p, q)
    p, q = get_probs(list_of_tuples)

    return kl_divergence(p, q) if len(p) > 0 else 0.0


def compute_js_divergence(train_sample, test_sample, n_bins=10):
    e, p = compute_probs(train_sample, n=n_bins)
    _, q = (
        compute_probs(test_sample, n=e) if len(e) > 0 else (np.array([]), np.array([]))
    )

    list_of_tuples = support_intersection(p, q)
    p, q = get_probs(list_of_tuples)

    return js_divergence(p, q) if len(p) > 0 else 0.0


def cohen_d(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    dof = nx + ny - 2
    mu1 = np.mean(x)
    mu2 = np.mean(y)
    var1 = np.var(x, ddof=1)
    var2 = np.var(y, ddof=1)

    sp = np.sqrt(((nx - 1) * var1 + (ny - 1) * var2) / dof)
    return (mu1 - mu2) / (sp + 1e-10)


def parse_pattern(value):

    value = list(str(value))
    pat_value = []
    for i, val in enumerate(value):
        if i == 0:
            if val.isdigit():
                pat_value.append("\d")
            elif val.isalpha():
                pat_value.append("\l")
            else:
                pat_value.append("-")
        else:
            if val.isdigit() and not value[i - 1].isdigit():
                pat_value.append("\d")
            elif val.isalpha() and not value[i - 1].isalpha():
                pat_value.append("\l")
            elif val in string.punctuation and value[i - 1] not in string.punctuation:
                pat_value.append("-")
    return "".join(pat_value)


def comp_sample_pattern(sample):

    return sample.astype(str).apply(parse_pattern)


def convert_freq_for_one_samples(sample_p):
    counts_p = sample_p.value_counts()
    unique_p = counts_p.index.values
    frequencies_p = counts_p.values / len(sample_p)
    return frequencies_p, counts_p.values, unique_p


def comp_cat_js_div(sample_p, sample_q):
    combined_frequencies_p, combined_frequencies_q, _, _, _ = (
        convert_freq_for_two_samples(sample_p, sample_q)
    )
    return jensenshannon(combined_frequencies_p, combined_frequencies_q)


def comp_cat_l_inf(sample_p, sample_q):
    combined_frequencies_p, combined_frequencies_q, _, _, _ = (
        convert_freq_for_two_samples(sample_p, sample_q)
    )
    return chebyshev(combined_frequencies_p, combined_frequencies_q)


def comp_cat_cos(sample_p, sample_q):
    combined_frequencies_p, combined_frequencies_q, _, _, _ = (
        convert_freq_for_two_samples(sample_p, sample_q)
    )
    return cosine(combined_frequencies_p, combined_frequencies_q)


def comp_dist(sample_p, sample_q, dtype="numeric"):
    row_count_p = len(sample_p)
    sample_p = sample_p.dropna()
    sample_q = sample_q.dropna()

    if dtype == "numeric":
        if len(sample_p) == 0 or len(sample_q) == 0:
            return [0.0] * 17

        min_val = sample_p.min()
        max_val = sample_p.max()
        mean_val = sample_p.mean()
        median_val = sample_p.median()
        sum_val = sample_p.sum()
        range_val = max_val - min_val
        skewness = skew(sample_p)
        moment2 = moment(sample_p, moment=2)
        moment3 = moment(sample_p, moment=3)
        unique_ratio = len(sample_p.unique()) / len(sample_p)
        complete_ratio = len(sample_p) / row_count_p

        emd = wasserstein_distance(sample_p, sample_q)
        js_div = compute_js_divergence(sample_p, sample_q)
        kl_div = compute_kl_divergence(sample_p, sample_q)
        _, ks_p_val = ks_2samp(sample_p, sample_q)
        cohen_dist = cohen_d(sample_p, sample_q)

        dist_list = [
            emd,
            js_div,
            kl_div,
            ks_p_val,
            cohen_dist,
            min_val,
            max_val,
            mean_val,
            median_val,
            row_count_p,
            sum_val,
            range_val,
            skewness,
            moment2,
            moment3,
            unique_ratio,
            complete_ratio,
        ]
    else:
        if len(sample_p) == 0 or len(sample_q) == 0:
            return [0.0] * 20

        str_len = int(comp_string_len_vectorized(sample_p).mean())
        char_len = int(comp_char_len_vectorized(sample_p).mean())
        digit_len = int(comp_digit_len_vectorized(sample_p).mean())
        punc_len = int(comp_punc_len_vectorized(sample_p).mean())
        unique_ratio = len(sample_p.unique()) / len(sample_p)
        complete_ratio = len(sample_p) / row_count_p
        dist_val_count = len(sample_p.unique())

        combined_frequencies_p, combined_frequencies_q, _, _, _ = (
            convert_freq_for_two_samples(sample_p, sample_q)
        )
        l_1 = minkowski(combined_frequencies_p, combined_frequencies_q, 1)
        l_inf = chebyshev(combined_frequencies_p, combined_frequencies_q)
        cos = cosine(combined_frequencies_p, combined_frequencies_q)
        _, p_val = comp_cat_chisq(sample_p, sample_q)
        js_div = jensenshannon(combined_frequencies_p, combined_frequencies_q)
        kl_div = comp_cat_kl_div(sample_p, sample_q)

        pat_sample_p = comp_sample_pattern(sample_p)
        pat_sample_q = comp_sample_pattern(sample_q)
        pat_combined_frequencies_p, pat_combined_frequencies_q, _, _, _ = (
            convert_freq_for_two_samples(pat_sample_p, pat_sample_q)
        )
        pat_l_1 = minkowski(pat_combined_frequencies_p, pat_combined_frequencies_q, 1)
        pat_l_inf = chebyshev(pat_combined_frequencies_p, pat_combined_frequencies_q)
        pat_cos = cosine(pat_combined_frequencies_p, pat_combined_frequencies_q)
        _, pat_p_val = comp_cat_chisq(pat_sample_p, pat_sample_q)
        pat_js_div = jensenshannon(
            pat_combined_frequencies_p, pat_combined_frequencies_q
        )
        pat_kl_div = comp_cat_kl_div(pat_sample_p, pat_sample_q)

        dist_list = [
            l_1,
            l_inf,
            cos,
            p_val,
            row_count_p,
            js_div,
            kl_div,
            str_len,
            char_len,
            digit_len,
            punc_len,
            unique_ratio,
            complete_ratio,
            dist_val_count,
            pat_l_1,
            pat_l_inf,
            pat_cos,
            pat_p_val,
            pat_js_div,
            pat_kl_div,
        ]
    return dist_list


def comp_dist_multi_field(sample_p, sample_q, critical_field):
    mfd = multi_field_diff_score(sample_p, sample_q)
    mfj = multi_field_js_score(sample_p, sample_q, num_bins=5)

    unique_ratio = len(sample_p[critical_field].unique()) / len(sample_p)
    _, ks_p_val = ks_2samp(sample_p[critical_field], sample_q[critical_field])

    dist_list = [
        mfd["overall_diff_score"],
        mfj["overall_js_score"],
        unique_ratio,
        ks_p_val,
    ]

    return dist_list


if __name__ == "__main__":
    pass
