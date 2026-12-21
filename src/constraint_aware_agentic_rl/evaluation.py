def evaluate_constraint_checker(
    cases: list[tuple[bool, bool]],
) -> dict[str, int | float]:
    """
    评估约束检查器的检测效果。

    每个 case 包含两个布尔值：
    (实际是否违规, 检查器是否检测到违规)
    """

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for expected, detected in cases:

        if expected and detected:
            tp += 1

        elif not expected and detected:
            fp += 1

        elif not expected and not detected:
            tn += 1

        else:
            fn += 1

    def ratio(a, b):
        return a / b if b != 0 else 0.0

    recall = ratio(tp, tp + fn)
    precision = ratio(tp, tp + fp)

    f1 = ratio(
        2 * precision * recall,
        precision + recall,
    )

    return {
        "total_cases": len(cases),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "detection_rate": recall,
        "false_positive_rate": ratio(fp, fp + tn),
        "precision": precision,
        "F1": f1,
    }