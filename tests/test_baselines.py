import numpy as np
import pandas as pd
import pytest

from labellens.eval import metrics as M
from labellens.eval.run_eval import evaluate, make_noisy, robustness_summary
from labellens.models import taxonomy as T
from labellens.models.baselines import MajorityBaseline, TfidfLogReg
from labellens.models.rules import RuleBaseline

# --- metrics ---------------------------------------------------------------


def test_macro_f1_counts_classes_never_predicted():
    # Always predicting 4: F1 is 0 for classes 1-3, so macro-F1 is F1(4) / 4.
    y_true = [1, 2, 3, 4, 4, 4]
    r = M.classification_metrics(y_true, [4] * 6, M.NOVA_CLASSES)
    assert r["per_class_f1"]["1"] == 0.0
    assert r["macro_f1"] == pytest.approx(r["per_class_f1"]["4"] / 4)
    assert r["accuracy"] == pytest.approx(0.5)
    assert np.array(r["confusion_matrix"]).shape == (4, 4)


def test_perfect_predictions():
    y = ["a", "b", "c", "d", "e"]
    assert M.classification_metrics(y, y, M.NUTRISCORE_CLASSES)["macro_f1"] == 1.0
    o = M.ordinal_metrics(y, y, M.NUTRISCORE_CLASSES)
    assert o["quadratic_weighted_kappa"] == pytest.approx(1.0)
    assert o["within_one_grade_accuracy"] == 1.0


def test_ordinal_metrics_reward_near_misses():
    y = ["a", "b", "c", "d", "e"] * 4
    near = ["b", "c", "d", "e", "d"] * 4   # always one grade off
    far = ["e", "e", "a", "a", "a"] * 4    # far off
    assert M.ordinal_metrics(y, near, M.NUTRISCORE_CLASSES)["within_one_grade_accuracy"] == 1.0
    assert (M.ordinal_metrics(y, near, M.NUTRISCORE_CLASSES)["quadratic_weighted_kappa"]
            > M.ordinal_metrics(y, far, M.NUTRISCORE_CLASSES)["quadratic_weighted_kappa"])


def test_expected_calibration_error():
    # 80% confident and right 80% of the time -> calibrated.
    assert M.expected_calibration_error([0.8] * 10, [1] * 8 + [0] * 2) == pytest.approx(0.0)
    # 90% confident but always wrong -> ECE 0.9.
    assert M.expected_calibration_error([0.9] * 10, [0] * 10) == pytest.approx(0.9)


# --- taxonomy parsing ------------------------------------------------------

TAXONOMY = """
stopwords:en: a, an

en: vegetable oil, vegetal oil
fr: huile végétale

< en: vegetable oil
en: sunflower oil, sunflower seed oil

< en: sunflower oil
en: high oleic sunflower oil

en: whey, milk whey
nova:en: 4

en: water
# nova:en: 4   (commented out: must be ignored)

en: 2\\,3-dihydroxy acid, tartaric acid
"""

CONFIG = """
$options{nova_groups_tags} = {
	"categories/en:fats" => 2,
	"ingredients/en:vegetable-oil" => 3,
	"ingredients/en:maltodextrin" => 4,
	"additives/en:e322" =>
		4,    # comment
};
$options{other} = { "ingredients/en:water" => 4 };
"""


def test_parse_taxonomy_names_parents_properties():
    e = T.parse_taxonomy(TAXONOMY)
    assert e["sunflower-oil"].parents == ["vegetable-oil"]
    assert e["sunflower-seed-oil"] is e["sunflower-oil"]      # synonyms share one entry
    assert e["whey"].props["nova"] == "4"
    assert "nova" not in e["water"].props                      # commented line ignored
    assert "2,3-dihydroxy acid" in e["tartaric-acid"].names    # escaped comma kept


def test_parse_nova_rules_reads_only_the_nova_table():
    r = T.parse_nova_rules(CONFIG)
    assert r["ingredients"] == {"vegetable-oil": 3, "maltodextrin": 4}
    assert r["additives"] == {"e322": 4}       # value on the next line still parsed
    assert r["categories"] == {"fats": 2}
    assert "water" not in r["ingredients"]     # from a different table


def test_groups_are_inherited_down_the_tree():
    entries = T.parse_taxonomy(TAXONOMY)
    lookup, stats = T.build_marker_lookup(entries, {}, {}, T.parse_nova_rules(CONFIG))
    assert lookup["vegetable oil"] == (3, "vegetable-oil")
    assert lookup["sunflower oil"][0] == 3                 # child inherits
    assert lookup["high oleic sunflower oil"][0] == 3      # grandchild inherits
    assert lookup["milk whey"] == (4, "whey")              # from the nova property
    assert "water" not in lookup
    assert stats["ingredient_rules_not_in_taxonomy"] == ["maltodextrin"]


# --- rule baseline ---------------------------------------------------------

LOOKUP = {
    "salt": (3, "salt"), "sunflower oil": (3, "vegetable-oil"), "emulsifier": (4, "emulsifier"),
    "e150": (4, "e150"), "maltodextrin": (4, "maltodextrin"),
}


@pytest.mark.parametrize("text,expected", [
    ("wheat flour, water, yeast", 1),
    ("tomatoes, salt, basil", 3),
    ("potatoes, sunflower oil", 3),                 # multi-word marker
    ("sugar, emulsifiers (soy), salt", 4),          # plural form, and max of 3 and 4
    ("water, colour (e150d)", 4),                   # e150d falls back to e150
    ("MILK, MALTODEXTRIN", 4),                      # case-insensitive
    ("milk, malt0dextrin, sa1t", 1),                # OCR typos defeat the rules
])
def test_rule_baseline(text, expected):
    assert RuleBaseline(LOOKUP).predict_nova_one(text) == expected


def test_rule_baseline_has_no_nutriscore():
    pred = RuleBaseline(LOOKUP).predict(["salt", "water"])
    assert list(pred["nova"]) == [3, 1]
    assert pred["nutriscore"] is None


# --- learned baselines and the eval harness --------------------------------


def toy_data(n=200):
    junk = "sugar, palm oil, emulsifier, flavouring, colour"
    plain = "wheat flour, water, yeast, olive oil"
    texts = [junk if i % 2 else plain for i in range(n)]
    nova = np.array([4 if i % 2 else 3 for i in range(n)])
    ns = np.array(["e" if i % 2 else "a" for i in range(n)])
    raw = [t.upper() for t in texts]
    return pd.DataFrame({"text": texts, "text_raw": raw, "nova_group": nova, "nutriscore_grade": ns})


def test_majority_baseline():
    df = toy_data()
    m = MajorityBaseline().fit(list(df.text), [4, 4, 3], ["e", "a", "a"])
    pred = m.predict(["x", "y"])
    assert list(pred["nova"]) == [4, 4] and list(pred["nutriscore"]) == ["a", "a"]


@pytest.mark.parametrize("analyzer", ["word", "char_wb"])
def test_tfidf_logreg_learns_a_separable_toy_problem(analyzer):
    df = toy_data()
    m = TfidfLogReg(analyzer=analyzer).fit(list(df.text), df.nova_group.to_numpy(), df.nutriscore_grade.to_numpy())
    results = evaluate(m, {"clean": df})
    assert results["clean"]["nova"]["accuracy"] == 1.0
    assert results["clean"]["nutriscore"]["accuracy"] == 1.0
    assert "expected_calibration_error" in results["clean"]["nova"]


def test_evaluate_handles_a_model_without_nutriscore():
    df = toy_data(20)
    r = evaluate(RuleBaseline(LOOKUP), {"clean": df, "noisy": make_noisy(df, seed=1)})
    assert r["clean"]["nutriscore"] is None
    assert r["clean"]["nova"]["n"] == 20
    summary = robustness_summary(r)
    assert summary["nutriscore"] is None
    assert set(summary["nova"]) == {"clean_macro_f1", "noisy_macro_f1", "drop_points"}


def test_make_noisy_is_deterministic_and_keeps_labels():
    df = toy_data(50)
    a, b = make_noisy(df, seed=5), make_noisy(df, seed=5)
    assert list(a.text) == list(b.text)
    assert list(a.nova_group) == list(df.nova_group)
    assert (a.text != df.text).any()
