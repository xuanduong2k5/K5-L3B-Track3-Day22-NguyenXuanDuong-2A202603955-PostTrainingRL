"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if (type(n) is not int or type(c) is not int or type(k) is not int
            or not 1 <= k <= n or not 0 <= c <= n):
        raise ValueError("n, c hoặc k nằm ngoài miền hợp lệ.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(value, dict) for value in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    keys = set(a)
    if (not keys or keys != set(b) or keys != set(families)
            or any(not isinstance(task_id, str) or not task_id for task_id in keys)
            or any(not isinstance(families[task_id], str) or not families[task_id] for task_id in keys)
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for values in (a, b) for value in values.values())
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Dữ liệu bootstrap không hợp lệ.")
    deltas = {task_id: a[task_id] - b[task_id] for task_id in keys}
    by_family = {}
    for task_id in sorted(keys):
        by_family.setdefault(families[task_id], []).append(task_id)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        chosen = []
        for family in sorted(by_family):
            ids = by_family[family]
            chosen.extend(ids[rng.randrange(len(ids))] for _ in ids)
        samples.append(sum(deltas[task_id] for task_id in chosen) / len(chosen))
    samples.sort()
    lower_index = math.ceil(0.025 * iters) - 1
    upper_index = math.ceil(0.975 * iters) - 1
    estimate = sum(deltas.values()) / len(deltas)
    return estimate, samples[lower_index], samples[upper_index]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải chứa các số nguyên dương duy nhất.")
    required = {"checkpoint", "family", "id", "sample_idx", "greedy",
                "formatted", "truncated", "correct", "length"}
    grouped = {}
    seen_samples = set()
    id_families = {}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("Thiếu trường trong completion.")
        checkpoint, family, task_id = row["checkpoint"], row["family"], row["id"]
        sample_idx, correct, length = row["sample_idx"], row["correct"], row["length"]
        if (any(not isinstance(value, str) or not value for value in (checkpoint, family, task_id))
                or type(sample_idx) is not int or sample_idx < 0
                or type(row["greedy"]) is not bool or type(row["formatted"]) is not bool
                or type(row["truncated"]) is not bool or type(correct) is not int or correct not in (0, 1)
                or type(length) is not int or length < 0):
            raise ValueError("Kiểu hoặc miền completion không hợp lệ.")
        key = (checkpoint, task_id)
        if key in id_families and id_families[key] != family:
            raise ValueError("Một ID không thể thuộc nhiều họ trong checkpoint.")
        id_families[key] = family
        sample_key = (checkpoint, task_id, sample_idx)
        if sample_key in seen_samples:
            raise ValueError("sample_idx bị trùng trong một ID.")
        seen_samples.add(sample_key)
        grouped.setdefault(checkpoint, {}).setdefault(task_id, []).append(row)

    for task_rows in (rows_by_id for checkpoint_rows in grouped.values()
                      for rows_by_id in checkpoint_rows.values()):
        normal = [row for row in task_rows if not row["greedy"]]
        greedy = [row for row in task_rows if row["greedy"]]
        if len(greedy) != 1 or not normal or any(k > len(normal) for k in k_list):
            raise ValueError("Mỗi ID cần mẫu thường và đúng một greedy; k phải vừa số mẫu.")

    def metrics_for(subset):
        by_id = {}
        for row in subset:
            by_id.setdefault(row["id"], []).append(row)
        result = {}
        for k in k_list:
            per_id = []
            for task_rows in by_id.values():
                normal_rows = [row for row in task_rows if not row["greedy"]]
                correct_count = sum(row["correct"] for row in normal_rows)
                per_id.append(pass_at_k(len(normal_rows), correct_count, k))
            result[f"pass_at_{k}"] = sum(per_id) / len(per_id)
        greedy_rows = [row for row in subset if row["greedy"]]
        result["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / len(greedy_rows)
        result["format_rate"] = sum(row["formatted"] for row in subset) / len(subset)
        result["truncation_rate"] = sum(row["truncated"] for row in subset) / len(subset)
        result["mean_length"] = sum(row["length"] for row in subset) / len(subset)
        return result

    summaries = {}
    for checkpoint in sorted(grouped):
        checkpoint_rows = [row for row in rows if row["checkpoint"] == checkpoint]
        by_family = {}
        for row in checkpoint_rows:
            by_family.setdefault(row["family"], []).append(row)
        summary = metrics_for(checkpoint_rows)
        summary["by_family"] = {
            family: metrics_for(by_family[family]) for family in sorted(by_family)
        }
        summaries[checkpoint] = summary
    return summaries
