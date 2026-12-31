"""Scores for each class, taken from an Ultralytics evaluation."""


def extract_class_metrics(results) -> dict[str, dict[str, float]]:
    """
    Collect the scores of every labelled class, keyed by class name.

    Ultralytics only scores classes that have labels, so its score arrays are
    shorter than the class list: position 9 may hold class 11. The object counts
    are different and use the class ID as position.

    Args:
        results: The value returned by model.val().

    Returns:
        For each class: support (labelled objects), precision, recall, ap50 and
        ap50_95.
    """
    box = results.box
    metrics = {}
    for position, class_id in enumerate(box.ap_class_index):
        class_id = int(class_id)
        metrics[results.names[class_id]] = {
            "support": int(results.nt_per_class[class_id]),
            "precision": round(float(box.p[position]), 6),
            "recall": round(float(box.r[position]), 6),
            "ap50": round(float(box.ap50[position]), 6),
            "ap50_95": round(float(box.ap[position]), 6),
        }
    return metrics
