"""Layer 1: loading, representations, U* (§7.3) and scoring (§6/§7.4)."""
import json
import math

import pytest

from bench import instance as I
from bench.instance import HiddenUtility, load_instance, score_episode
from tests.synth import CONTEXT_V3, write_table
from verifier import verify as V


# ---- loading ------------------------------------------------------------------
def test_full_synthetic_table_loads(inst):
    assert inst.n_designs == 1408
    assert inst.manifest["cardinalities"] == [2, 8, 8, 11]
    assert inst.manifest["canonical"] is False          # synthetic, never the real table
    assert inst.manifest["context_canonical"] is False  # synthetic context, not canonical
    assert inst.manifest["context_sha256"] == I.sha256_file(CONTEXT_V3)
    assert len(inst.onehot(0)) == 29 and sum(inst.onehot(0)) == 4
    assert inst.labels(0) == ["P0O0", "P1O0", "P2O0", "P3O0"]


def test_onehot_matches_labels(inst):
    for i in (0, 1, 777, 1407):
        vec, pos = inst.onehot(i), 0
        for j, opts in enumerate(inst.options):
            block = vec[pos:pos + len(opts)]
            assert block.index(1) == opts.index(inst.labels(i)[j]) and sum(block) == 1
            pos += len(opts)


def test_headerless_table_gives_same_ids(tmp_path, table_dir):
    a = load_instance(table_dir)
    b = load_instance(write_table(tmp_path / "nohdr", header=False))
    assert a.outcomes == b.outcomes and a.categories == b.categories


@pytest.mark.parametrize("mutate,msg", [
    (lambda rows: rows.pop(), "complete factorial"),
    (lambda rows: rows.__setitem__(1, rows[0]), "duplicate"),
    (lambda rows: rows[3].__setitem__(5, "nan"), "non-finite"),
    (lambda rows: rows[3].__setitem__(4, "-1.0"), "d is an absolute deviation"),
    (lambda rows: rows[3].__setitem__(0, "XX"), "category not in config"),
    (lambda rows: rows[3].append("1"), "columns"),
])
def test_invalid_tables_rejected(tmp_path, mutate, msg):
    write_table(tmp_path / "bad", cards=(2, 3, 3, 4), rows_override=mutate)
    with pytest.raises(ValueError, match=msg):
        load_instance(tmp_path / "bad")


def test_require_canonical_refuses_synthetic(table_dir):
    with pytest.raises(ValueError, match="canonical"):
        load_instance(table_dir, CONTEXT_V3, require_canonical=True)


def test_canonical_constants_and_synthetic_context_hash():
    assert I.CANONICAL_DATA_SHA256 == V.CANON_DATA
    assert (I.CANONICAL_G_MIN, I.CANONICAL_G_MAX) == V.CANON_G == (-1.18847838, -0.29354148)
    assert I.CANONICAL_CONTEXT_SHA256 != I.sha256_file(CONTEXT_V3)
    assert I.sha256_file(CONTEXT_V3) == I.sha256_bytes(CONTEXT_V3.read_bytes())


def test_optional_descriptor_and_smiles_files(tmp_path, small_dir, small):
    desc = tmp_path / "descriptors.csv"          # Olympus native format: param,option,name,value
    lines = []
    for n, opts in zip(small.parameter_names, small.options):
        for k, o in enumerate(opts):
            lines.append(f"{n},{o},a,{k * 0.5}")
            if n != "r1_label":                  # positions may have different descriptor sets
                lines.append(f"{n},{o},b,{k}")
    desc.write_text("\n".join(lines) + "\n")
    smi = write_bsmiles(tmp_path / "substituents.json", small)
    full = load_instance(small_dir, CONTEXT_V3, desc, smi)
    assert full.descriptors["r1_label"]["P0O1"] == {"a": 0.5}
    assert full.descriptors["r3_label"]["P1O2"] == {"a": 1.0, "b": 2.0}  # raw values
    assert full.smiles["substituents"]["r5_label"]["P3O3"] == "[*]N(C)C"
    assert full.smiles["molecules"][0] == "C(C)(C)C(C)C"
    i = full.categories.index((1, 2, 0, 3))
    assert full.smiles["molecules"][i] == "C(OC)(C#N)C(C)N(C)C"
    assert full.manifest["smiles_source"] == {"source_status": "pilot", "source_window": "B-smiles",
                                              "source_unresolved": ["U1"]}
    assert full.manifest["descriptors_sha256"] and full.manifest["smiles_sha256"]
    from bench.protocol import AlternatingConfig, Switches, public_info
    pub = public_info(full, AlternatingConfig(), Switches())
    assert pub["representations"]["descriptors"] == full.descriptors
    assert pub["representations"]["smiles"]["substituents"] == full.smiles["substituents"]
    desc.write_text("\n".join(lines[:-1]) + "\n")          # one option loses its descriptors
    with pytest.raises(ValueError, match="descriptors for r5_label/P3O3"):
        load_instance(small_dir, CONTEXT_V3, desc, smi)
    desc.write_text("\n".join(lines + [lines[0]]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_instance(small_dir, CONTEXT_V3, desc, smi)
    desc.write_text("\n".join(lines) + "\n")
    for frag, msg in (("[*]c1ccccc1", "assemblable"), ("C", "assemblable"), ("[*]C[*]", "assemblable")):
        write_bsmiles(smi, small, override={("r3_label", "P1O1"): frag})
        with pytest.raises(ValueError, match=msg):
            load_instance(small_dir, CONTEXT_V3, desc, smi)
    write_bsmiles(smi, small, drop=("r5_label", "P3O0"))
    with pytest.raises(ValueError, match="cover exactly"):
        load_instance(small_dir, CONTEXT_V3, desc, smi)


def test_descriptor_names_checked_against_config(tmp_path):
    from tests.synth import write_table
    d = write_table(tmp_path / "t", cards=(2, 3, 3, 4))
    cfg = json.loads((d / "config.json").read_text())
    for p in cfg["parameters"]:
        p["descriptors"] = ["a"]
    (d / "config.json").write_text(json.dumps(cfg))
    desc = tmp_path / "descriptors.csv"
    rows = [f"{p['name']},{o},a,1.0" for p in cfg["parameters"] for o in p["options"]]
    desc.write_text("\n".join(rows) + "\n")
    assert load_instance(d, None, desc).descriptors["r1_label"]["P0O0"] == {"a": 1.0}
    desc.write_text("\n".join(r.replace(",a,", ",z,") for r in rows) + "\n")
    with pytest.raises(ValueError, match="config"):
        load_instance(d, None, desc)


FRAGS = ["[*]C", "[*]OC", "[*]C#N", "[*]N(C)C"]
CORE = "C([*:1])([*:3])C([*:4])[*:5]"


def write_bsmiles(path, inst, override=None, drop=None):
    """Toy acyclic scaffold, unrelated to the benchmark molecules; loader-schema validation only."""
    positions = {}
    for pos, (n, opts) in zip(("R1", "R3", "R4", "R5"), zip(inst.parameter_names, inst.options)):
        options = [{"label": o, "fragment_smiles": (override or {}).get((n, o), FRAGS[k % len(FRAGS)]),
                    "caveats": ["evaluator-side only"]} for k, o in enumerate(opts) if (n, o) != drop]
        positions[pos] = {"olympus_param": n, "n_options": len(opts), "options": options}
    path.write_text(json.dumps({"status": "pilot", "window": "B-smiles",
                                "scaffold": {"core_smiles_with_attachment_maps": CORE},
                                "positions": positions, "unresolved": [{"id": "U1"}]}))
    return path


# ---- U* ----------------------------------------------------------------------
U = HiddenUtility(-1.2, -0.2)


def test_utility_components_hand_values():
    assert U.components(0.0, 2.04, -1.2) == (1.0, 0.5, 1.0)
    assert U.components(25.0, 2.04, -0.2)[0] == 1.0                        # window edge
    assert U.components(50.0, 0, 0)[0] == pytest.approx(math.exp(-0.5))     # one sigma outside
    assert U.components(0, 2.14, 0)[1] == pytest.approx(1 / (1 + math.e))  # one slope above mid
    assert U.components(0, 2.04, -0.7)[2] == pytest.approx(0.5)


def test_utility_geometric_mean_and_range():
    assert U((10.0, 2.04, -1.2)) == pytest.approx(0.5 ** (1 / 3))
    assert U((10.0, 1.0, -0.2)) == 0.0                                      # G = G_max -> 0
    assert U((300.0, 9.0, -1.0)) >= 0.0                                    # no overflow
    assert U((0.0, -5.0, -1.2)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        U((0.0, 2.0, -1.3))


def test_utility_monotone_in_each_property():
    base = (30.0, 2.0, -0.8)
    assert U((40.0, 2.0, -0.8)) < U(base) < U((26.0, 2.0, -0.8))
    assert U((30.0, 2.1, -0.8)) < U(base) < U((30.0, 1.9, -0.8))
    assert U((30.0, 2.0, -0.7)) < U(base) < U((30.0, 2.0, -0.9))


def test_utility_matches_independent_implementation(inst, table_dir):
    _, _, ys, sha = V.read_table(table_dir)
    vu, rng = V.make_utility(ys, sha)
    assert rng == (inst.utility.g_min, inst.utility.g_max)
    assert max(abs(inst.u(i) - vu(y)) for i, y in enumerate(ys)) < 1e-14


def test_synthetic_instance_is_nondegenerate(inst):
    us = [inst.u(i) for i in range(inst.n_designs)]
    assert 0.0 <= min(us) and max(us) <= 1.0 and len(set(us)) > 1000


# ---- scoring -----------------------------------------------------------------
def test_score_definitions(inst):
    order = sorted(range(inst.n_designs), key=inst.u, reverse=True)
    best = order[0]
    evaluated = order[5:25] + [best]
    rec = order[10:13]
    s = score_episode(inst, evaluated, rec, [order[20:23], order[5:8], rec], n_intermediate=2)
    assert s["failed"] is False and s["u_min"] == inst.u_min()
    assert s["u_star"] == inst.u(best) == inst.u_star()
    assert s["u_final"] == inst.u(order[10])                  # best-of-set
    assert s["regret"] == inst.u_star() - inst.u(order[10])
    assert s["search_loss"] == 0.0                             # best design was evaluated
    assert s["select_loss"] == pytest.approx(s["regret"])
    assert s["search_loss"] + s["select_loss"] == pytest.approx(s["regret"], abs=1e-15)
    assert s["intermediate_set_utilities"] == [inst.u(order[20]), inst.u(order[5])]


def test_zero_regret_when_optimum_recommended(inst):
    best = inst.argmax_ids()[0]
    others = [i for i in range(3) if i != best][:2]
    s = score_episode(inst, others + [best], others + [best])
    assert s["regret"] == 0.0 and s["select_loss"] == 0.0 and s["search_loss"] == 0.0
