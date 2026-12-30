import pytest

from src.matching import (
    GroundTruth,
    MatchResult,
    Prediction,
    match_predictions,
)

PERSON = 0
CAR = 2

BOX_A = (0, 0, 10, 10)
BOX_B = (20, 0, 30, 10)

# Two overlapping objects, used to test which one a prediction is matched with
LEFT_GT = GroundTruth((0, 0, 10, 10), PERSON)
RIGHT_GT = GroundTruth((3, 0, 13, 10), PERSON)

# Each case: predictions, ground truths, expected result (threshold = 0.5)
MATCH_CASES = [
    pytest.param(
        [Prediction(BOX_A, PERSON, 0.9)],
        [GroundTruth(BOX_A, PERSON)],
        MatchResult(tp=1, fp=0, fn=0),
        id="PM-001_perfect_match",
    ),
    pytest.param(
        [Prediction((0, 0, 10, 4), PERSON, 0.9)],  # IoU = 0.4
        [GroundTruth(BOX_A, PERSON)],
        MatchResult(tp=0, fp=1, fn=1),
        id="PM-002_iou_below_threshold",
    ),
    pytest.param(
        [Prediction(BOX_A, CAR, 0.9)],
        [GroundTruth(BOX_A, PERSON)],
        MatchResult(tp=0, fp=1, fn=1),
        id="PM-003_wrong_class",
    ),
    pytest.param(
        [Prediction(BOX_A, PERSON, 0.9), Prediction(BOX_A, PERSON, 0.8)],
        [GroundTruth(BOX_A, PERSON)],
        MatchResult(tp=1, fp=1, fn=0),
        id="PM-004_duplicate_predictions",
    ),
    pytest.param(
        [],
        [GroundTruth(BOX_A, PERSON), GroundTruth(BOX_B, CAR)],
        MatchResult(tp=0, fp=0, fn=2),
        id="PM-005_empty_predictions",
    ),
    pytest.param(
        [Prediction(BOX_A, PERSON, 0.9), Prediction(BOX_B, CAR, 0.8)],
        [],
        MatchResult(tp=0, fp=2, fn=0),
        id="PM-006_empty_ground_truths",
    ),
    pytest.param(
        [],
        [],
        MatchResult(tp=0, fp=0, fn=0),
        id="PM-007_both_empty",
    ),
    pytest.param(
        [Prediction(BOX_A, PERSON, 0.9), Prediction(BOX_B, CAR, 0.8)],
        [GroundTruth(BOX_A, PERSON), GroundTruth(BOX_B, CAR)],
        MatchResult(tp=2, fp=0, fn=0),
        id="PM-008_multiple_valid_matches",
    ),
    pytest.param(
        [Prediction((0, 0, 10, 5), PERSON, 0.9)],  # IoU = 0.5
        [GroundTruth(BOX_A, PERSON)],
        MatchResult(tp=1, fp=0, fn=0),
        id="PM-009_iou_equals_threshold",
    ),
    pytest.param(
        [
            Prediction((0, 0, 10, 9), PERSON, 0.9),  # match
            Prediction((0, 0, 10, 8), PERSON, 0.8),  # duplicate
            Prediction(BOX_B, PERSON, 0.7),  # wrong class
        ],
        [GroundTruth(BOX_A, PERSON), GroundTruth(BOX_B, CAR)],
        MatchResult(tp=1, fp=2, fn=1),
        id="PM-010_mixed_results",
    ),
]


@pytest.mark.parametrize("predictions, ground_truths, expected", MATCH_CASES)
def test_match_counts(predictions, ground_truths, expected):
    assert match_predictions(predictions, ground_truths) == expected


def test_higher_confidence_is_matched_first():
    """PM-011: matching the low-confidence box first would give two TPs."""
    predictions = [
        Prediction((-2, 0, 8, 10), PERSON, 0.6),  # only fits LEFT_GT
        Prediction((1, 0, 11, 10), PERSON, 0.9),  # fits both, LEFT_GT is best
    ]

    result = match_predictions(predictions, [LEFT_GT, RIGHT_GT])

    assert result == MatchResult(tp=1, fp=1, fn=1)


@pytest.mark.parametrize("ground_truths", [
    pytest.param([LEFT_GT, RIGHT_GT], id="best_first"),
    pytest.param([RIGHT_GT, LEFT_GT], id="best_last"),
])
def test_best_iou_is_selected(ground_truths):
    """PM-012: picking the worse box first would leave the second unmatched."""
    predictions = [
        Prediction((1, 0, 11, 10), PERSON, 0.9),  # fits both, LEFT_GT is best
        Prediction((5, 0, 15, 10), PERSON, 0.6),  # only fits RIGHT_GT
    ]

    result = match_predictions(predictions, ground_truths)

    assert result == MatchResult(tp=2, fp=0, fn=0)


def test_matched_ground_truth_is_skipped():
    """PM-016: the second box must move on to the ground truth still free."""
    predictions = [
        Prediction((1, 0, 11, 10), PERSON, 0.9),  # takes LEFT_GT
        Prediction((1, 0, 11, 10), PERSON, 0.8),  # LEFT_GT is taken
    ]

    result = match_predictions(predictions, [LEFT_GT, RIGHT_GT])

    assert result == MatchResult(tp=2, fp=0, fn=0)


@pytest.mark.parametrize("threshold", [
    pytest.param(-0.1, id="negative"),
    pytest.param(0, id="zero"),
    pytest.param(1.1, id="above_one"),
    pytest.param(float("nan"), id="nan"),
])
def test_invalid_threshold_raises_error(threshold):
    """PM-013"""
    with pytest.raises(ValueError, match="IoU threshold"):
        match_predictions([], [], iou_threshold=threshold)


def test_inputs_are_not_modified():
    """PM-014: predictions are out of order, so in-place sorting is caught."""
    predictions = [
        Prediction(BOX_A, PERSON, 0.3),
        Prediction(BOX_B, CAR, 0.9),
    ]
    ground_truths = [GroundTruth(BOX_A, PERSON), GroundTruth(BOX_B, CAR)]
    original_predictions = list(predictions)
    original_ground_truths = list(ground_truths)

    match_predictions(predictions, ground_truths)

    assert predictions == original_predictions
    assert ground_truths == original_ground_truths


@pytest.mark.parametrize("predictions, ground_truths, _expected", MATCH_CASES)
def test_matching_invariants(predictions, ground_truths, _expected):
    """PM-015: every box is counted exactly once."""
    result = match_predictions(predictions, ground_truths)

    assert min(result.tp, result.fp, result.fn) >= 0
    assert result.tp + result.fp == len(predictions)
    assert result.tp + result.fn == len(ground_truths)
