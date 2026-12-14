import json

import numpy as np
import pytest

from bench.instance import load_instance
from bench.landscapes import analyze, geometry, main, metrics
from bench.protocol import STANDARD_CONFIGS, Switches, public_info
from bench.runner import run_episode
from bench.scenarios import SCENARIOS, VERSION, ScenarioUtility
from verifier.verify import scenario_utility, verify


def test_strict_layers_duplicate_points_and_tied_cutoff():
    z, depth, distance = geometry([(2, 2, 2), (0, 0, 0), (1, 1, 1), (1, 1, 1), (0, 1, 0)])
    assert depth.tolist() == [4, 1, 3, 3, 2]
    assert distance == pytest.approx([np.sqrt(3), 0, np.sqrt(.75), np.sqrt(.75), .5])
    m = metrics([0, .25, 1, 1, .25], z, depth, distance)
    assert m["front_gap"] == .75 and m["front_enrichment"] == 0
    assert m["depth_counts"] == [0, 0, 2, 0] and m["rms_radius"] == 0
    assert m["count"] == m["within_0.05"] == 2
    with pytest.raises(ValueError, match="percent"):
        metrics([1] * 5, z, depth, distance, 0)


def test_target_modes_plateau_and_dominance():
    rows = [(0, 0, 0), (1, 1, 1), (.32, .42, .60), (.50, .60, .72)]
    def utility(name):
        return ScenarioUtility.calibrate(name, rows)
    assert utility("aligned")(rows[0]) == 1
    assert utility("central")(rows[2]) == utility("deep")(rows[3]) == 1
    assert utility("central")(rows[0]) < utility("central")(rows[2])
    assert utility("diffuse")(rows[2]) == utility("diffuse")(rows[3]) == 1
    assert utility("bimodal")((.05, .09, .34)) == utility("bimodal")((.48, .55, .70)) == 1
    assert utility("interaction")((.5, .25, .575)) == pytest.approx(1)
    with pytest.raises(ValueError, match="nonconstant"):
        ScenarioUtility.calibrate("deep", [(0, 0, 0), (1, 1, 0)])
    with pytest.raises(ValueError, match="unknown"):
        utility("typo")


class FixedPolicy:
    """Exercise both feedback paths with identical property evaluations."""
    def start(self, public):
        self.actions = []
        for stage in range(3):
            self.actions.extend({"type": "evaluate", "design": i}
                                for i in range(20 * stage, 20 * (stage + 1)))
            if public["rules"]["protocol"] == "multistage" or stage == 2:
                self.actions.append({"type": "recommend", "designs": [0, 1, 2]})
            else:
                self.actions.append({"type": "utility", "design": stage})

    def act(self, feedback):
        return self.actions.pop(0)


@pytest.mark.parametrize("name", SCENARIOS)
def test_hidden_scenario_and_replay(name, small_dir, tmp_path):
    original = load_instance(small_dir)
    task = load_instance(small_dir, scenario=name)
    assert original.outcomes == task.outcomes
    spec = task.manifest["utility"]
    if name == "original":
        assert task.manifest == original.manifest
    else:
        assert spec["scenario"] == name and spec["version"] == VERSION
        independent = scenario_utility(task.outcomes, spec)
        for i, row in enumerate(task.outcomes):
            assert 0 <= task.u(i) <= 1
            assert task.u(i) == pytest.approx(independent(row), abs=1e-12)
    for protocol, cfg in STANDARD_CONFIGS.items():
        assert public_info(task, cfg, Switches()) == public_info(original, cfg, Switches())
        path = tmp_path / f"{protocol}.jsonl"
        end = run_episode(task, cfg, FixedPolicy(), log_path=path)
        assert end["status"] == "completed" and end["counts"]["utility_observations"] > 0
        assert end["scores"]["u_final"] == max(task.u(i) for i in range(3))
        result = verify(path, small_dir, require_standard=True, expected_scenario=name)
        assert result["ok"], result["errors"]


def test_replay_rejects_changed_calibration_and_wrong_scenario(tmp_path, small_dir):
    task = load_instance(small_dir, scenario="central")
    path = tmp_path / "ep.jsonl"
    run_episode(task, STANDARD_CONFIGS["alternating"], FixedPolicy(), log_path=path)
    assert not verify(path, small_dir, expected_scenario="near")["ok"]
    lines = path.read_text().splitlines()
    header = json.loads(lines[0])
    header["instance"]["utility"]["low"][0] += .1
    path.write_text("\n".join([json.dumps(header), *lines[1:]]))
    assert not verify(path, small_dir)["ok"]


def test_aggregate_cli(tmp_path, small_dir):
    out = tmp_path / "summary.json"
    main(["--data-dir", str(small_dir), "--out", str(out)])
    data = json.loads(out.read_text())
    assert not data["canonical_table"]
    assert list(data["scenarios"]) == list(SCENARIOS)
    assert sum(data["layer_counts"]) == data["designs"]
    for name, row in data["scenarios"].items():
        assert sum(row["depth_counts"]) == row["count"]
        assert row["on_front"] == row["depth_counts"][0]
        if name in ("aligned", "original", "localized-g", "localized-e"):
            assert row["front_gap"] == 0
    assert analyze(load_instance(small_dir, scenario="deep")) == data


def test_all_scenarios_use_paired_seeds_and_separate_logs(small_dir, tmp_path):
    from pilot.run_methods import main as run
    out = tmp_path / "paired"
    run(["--data-dir", str(small_dir), "--scenario", "all", "--methods", "random",
         "--protocols", "alternating", "--seeds", "7", "--out", str(out)])
    rows = json.loads((out / "summary.json").read_text())
    assert [r["scenario"] for r in rows] == list(SCENARIOS)
    trajectories = set()
    for row in rows:
        assert row["regret"] == pytest.approx(row["search_loss"] + row["select_loss"])
        log = out / row["scenario"] / "random-alternating-s7.jsonl"
        assert verify(log, small_dir, expected_scenario=row["scenario"])["ok"]
        trajectories.add(tuple(json.loads(log.read_text().splitlines()[-1])["evaluated"]))
    assert len(trajectories) == 1
