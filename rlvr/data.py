"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from .prompting import prompt_hash


_TOKEN = re.compile(r"\s+|[0-9]+|[()+*-]")


def _expression_tree(expr):
    tokens = []
    positions = []
    position = 0
    while position < len(expr):
        match = _TOKEN.match(expr, position)
        if match is None:
            raise ValueError("Biểu thức chứa ký tự hoặc toán tử không hợp lệ.")
        token = match.group()
        if not token.isspace():
            tokens.append(token)
            positions.append((position, match.end()))
        position = match.end()

    cursor = 0

    def atom():
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError("Biểu thức chưa hoàn chỉnh.")
        token = tokens[cursor]
        if token == "-":
            cursor += 1
            if (cursor >= len(tokens) or positions[cursor - 1][1] != positions[cursor][0]
                    or not re.fullmatch(r"[0-9]+", tokens[cursor])):
                raise ValueError("Chỉ chấp nhận dấu âm trước literal số.")
            value = -int(tokens[cursor])
            cursor += 1
            return value
        if token == "(":
            cursor += 1
            value = expression()
            if cursor >= len(tokens) or tokens[cursor] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng.")
            cursor += 1
            return value
        if re.fullmatch(r"[0-9]+", token):
            cursor += 1
            return int(token)
        raise ValueError("Literal biểu thức không hợp lệ.")

    def product():
        nonlocal cursor
        value = atom()
        while cursor < len(tokens) and tokens[cursor] == "*":
            cursor += 1
            value = ("*", value, atom())
        return value

    def expression():
        nonlocal cursor
        value = product()
        while cursor < len(tokens) and tokens[cursor] in {"+", "-"}:
            op = tokens[cursor]
            cursor += 1
            value = (op, value, product())
        return value

    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    tree = expression()
    if cursor != len(tokens):
        raise ValueError("Biểu thức sai cú pháp.")
    return tree


def _canonical_expression(node):
    if type(node) is int:
        return str(node)
    op, left, right = node
    left = _canonical_expression(left)
    right = _canonical_expression(right)
    if op in {"+", "*"}:
        left, right = sorted((left, right))
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical_expression(_expression_tree(expr))


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("rows phải là list và heldout_families phải là tuple.")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("Tên họ held-out không hợp lệ.")
    priorities = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng dữ liệu phải là dict.")
        task_id, family, expr = row.get("id"), row.get("family"), row.get("expr")
        split, prompt = row.get("split"), row.get("prompt")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or not isinstance(expr, str) or not isinstance(prompt, list)
                or not isinstance(split, str) or split not in priorities):
            raise ValueError("Cấu trúc dòng dữ liệu không hợp lệ.")
        try:
            prompt_digest = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            fingerprint = expr_fingerprint(expr)
        except (TypeError, ValueError) as error:
            raise ValueError("Prompt, biểu thức hoặc dòng dữ liệu không hợp lệ.") from error
        assigned_split = "heldout" if family in heldout_families else split
        if assigned_split != "heldout" and split not in {"train_pool", "dev"}:
            raise ValueError("Họ không held-out phải thuộc train_pool hoặc dev.")
        candidates.append((task_id, priorities[assigned_split], canonical_row,
                           row, prompt_digest, fingerprint, assigned_split))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, row, prompt_digest, fingerprint, split in sorted(
            candidates, key=lambda item: (item[0], item[1], item[2])):
        if task_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_exprs.add(fingerprint)
        result[split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if (isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
            or not 0 <= p <= 1 or type(G) is not int or G < 1):
        raise ValueError("p hoặc G nằm ngoài miền hợp lệ.")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (not isinstance(passrates, list) or type(n) is not int or n < 0
            or type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8
            or type(per_family) is not bool):
        raise ValueError("Tham số lựa chọn không hợp lệ.")
    seen = set()
    eligible = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Dòng passrate không hợp lệ.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or task_id in seen
                or not isinstance(family, str) or not family or type(count) is not int
                or not 0 <= count <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError("Dòng passrate chứa trường sai hoặc ID trùng.")
        seen.add(task_id)
        if lo <= count <= hi:
            eligible.append(row)
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ ID đủ điều kiện.")
    if not per_family or n == 0:
        return [row["id"] for row in eligible[:n]]
    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    selected = []
    positions = {family: 0 for family in by_family}
    families = sorted(by_family)
    while len(selected) < n:
        for family in families:
            index = positions[family]
            if index < len(by_family[family]):
                selected.append(by_family[family][index])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    counts = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Dòng passrate không hợp lệ.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or task_id in counts
                or not isinstance(family, str) or not family or type(count) is not int
                or not 0 <= count <= 8
                or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))):
            raise ValueError("Dòng passrate chứa trường sai hoặc ID trùng.")
        counts[task_id] = count
    if any(not isinstance(task_id, str) for task_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Danh sách ID chứa kiểu sai hoặc ID trùng.")
    if any(task_id not in counts for task_id in ids):
        raise ValueError("ID yêu cầu không tồn tại trong passrates.")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")
    if not ids:
        return 0.0
    return sum(zero_std_prob(counts[task_id] / 8, G) for task_id in ids) / len(ids)
