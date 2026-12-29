"""NRL dataset preparation and evaluator checks. No optimization methods."""
import csv
import json
from pathlib import Path

import pytest

from bench.foam import SCENARIOS, load_task
from bench.foam.audit import audit
from bench.foam.prepare import SOURCE, components, prepare, select, timed
from bench.foam.task import FoamTask, cost_index, utility
from bench.instance import score_episode
from bench.protocol import MultiStageConfig, Switches


def test_doses_and_unknowns():
    sources = {"CL_A": "China Lake Synthesized", "G225": "Commercial",
               "CL_C8G3": "China Lake Synthesized"}
    recipe = components("CL_A_G225_DGBE_0.05_0.3_0.5", sources)
    assert cost_index(recipe) == pytest.approx((8 * .05 + 2 * .3 + .5) / 100)
    assert components("G225_CL_C8G3_0.3_0.2", sources)[1]["name"] == "CL_C8G3"
    for name in ["CL_A_G225_DGBE_#_0.3_0.5", "Unknown", "Buckeye 3%_3", "ComSor_X_3"]:
        assert cost_index(components(name, sources)) is None


def test_selection_is_paired_and_blind_to_success():
    assert timed("No Ext", {"No Ext"}) == (None, "failed")
    assert timed("NaN ", {"No Ext"}) == (None, "missing")
    catalog = [{"catalog_id": 0, "name": "example", "components": []}]
    row = dict(catalog_id=0, flow_ml_min=1350, expansion=8, extinction="observed",
               extinction_s=10, column=1, row=7, aged=False, fuel="gasoline")
    failure = dict(row, flow_ml_min=1650, expansion=6, extinction="failed",
                   extinction_s=None, row=6)
    trials = [row, dict(row, column=2, row=5), failure, dict(row, flow_ml_min=1349),
              dict(row, flow_ml_min=1500, expansion=None),
              dict(row, flow_ml_min=1500, extinction="missing", extinction_s=None),
              dict(row, flow_ml_min=1500, aged=True),
              dict(row, flow_ml_min=1500, fuel="heptane")]
    selected, = select(catalog, trials)
    assert selected["eligible_trials"] == 3
    assert selected["speed"] == 0 and selected["expansion"] == 6
    assert selected["extinction_s"] is None
    assert list(select(catalog, reversed(trials))) == [selected]


def test_anchors_and_price_models():
    assert utility(7, 1) == .5
    assert utility(7, 1, .02, .5) == .375
    assert utility(7, 1, .02, 1, True) == .5
    assert utility(6.99, 1, .02, 1, True) == 0
    assert utility(7, .99, .02, 1, True) == 0
    assert utility(8, 1) > utility(7, 1) > utility(7, .9)
    for _, weight, gated in SCENARIOS.values():
        assert utility(15, 0, .02, weight, gated) == 0
        assert utility(8, 2, .01, weight, gated) >= utility(8, 2, .02, weight, gated)
    with pytest.raises(ValueError):
        utility(7, 1, weight=.25)


def test_protocol_and_score():
    catalog = [{"name": str(i), "components": components("G_1", {"G": "Commercial"})}
               for i in range(3)]
    rows = [dict(catalog_id=i, expansion=7+i, speed=1, cost=.02) for i in range(3)]
    control = FoamTask(catalog, rows, "recipe_control")
    task = FoamTask(catalog, rows, "discount_50")
    public, session = task.start()
    assert public == control.start()[0]
    assert "weight" not in json.dumps(public)
    assert not session.step({"type": "utility", "design": 0})["accepted"]
    for i in range(3):
        y = session.step({"type": "evaluate", "design": i})["result"]["y"]
        assert y == {"expansion": 7+i, "speed": 1, "cost": .02}
    assert session.step({"type": "utility", "design": 0})["result"]["utility"] == .375
    session.step({"type": "recommend", "designs": [0, 1, 2]})
    assert score_episode(task, session.evaluated, session.final_recommendation)["regret"] == 0
    info, session = FoamTask(catalog, rows, "screen").start(
        MultiStageConfig(stages=1, evals_per_stage=3, feedback_stages=()), Switches(False, False))
    assert info["context"] is None
    assert session.step({"type": "evaluate", "design": 0})["result"]["y"] == {
        "expansion": 7, "speed": 1}


def test_reject_unpinned_input(tmp_path):
    path = tmp_path / "other.xlsx"
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(not SOURCE.exists(), reason="local ACS workbook required")
def test_real_workbook_and_release_audit(tmp_path):
    out = tmp_path / "dataset"
    manifest = prepare(SOURCE, out)
    assert (manifest["formulations"], manifest["gasoline"], manifest["recipes"]) == (195, 56, 22)
    assert manifest["fire_rows"] == {"heptane": 917, "gasoline": 595}
    assert manifest["non_extinctions"] == 5
    assert sum(manifest["exclusions"].values()) == 195 - 56
    with pytest.raises(FileExistsError):
        prepare(SOURCE, out)
    report = audit(out)
    assert report == json.loads(Path("results/nrl-foam/geometry.json").read_text())
    assert report["scenarios"]["procurement_75"]["performance"]["best_depth"] == 3
    with (out / "private/targets.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for name, (pool, _, _) in SCENARIOS.items():
        task = load_task(out, name)
        selected = [r for r in rows if r[name]]
        assert len(selected) == task.n_designs
        for i, row in enumerate(selected):
            assert int(row["catalog_id"]) == task.rows[i]["catalog_id"]
            assert float(row[name]) == task.u(i)
            assert 1350 <= float(row["flow_ml_min"]) <= 1650
            assert bool(row["extinction_s"]) == (float(row["speed"]) > 0)
        if pool == "recipes":
            assert report["scenarios"][name]["performance_and_cost"]["front_gap"] == 0
            assert task.start()[0] == load_task(out, "recipe_control").start()[0]
    (out / "private/responses.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="checksum"):
        load_task(out)
