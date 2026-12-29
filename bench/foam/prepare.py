"""Prepare one pinned NRL workbook into a new local dataset directory."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

from .task import FoamTask, PRICES, SCENARIOS, SOURCE_SHA256, VERSION, cost_index, digest

SOURCE = Path("data/nrl/ao5c01726_si_002.xlsx")
TARGET = 1500
TOLERANCE = 150
PRODUCTS = {"Buckeye 3%", "RF6", "Universal®F3 Green"}


def components(name, sources):
    # In this edition all embedded underscores occur in the first material,
    # except for CL_C8G3. Trailing numbers are nominal wt% in solution.
    parts = name.replace("CL_C8G3", "CL-C8G3").split("_")
    doses = []
    while parts and re.fullmatch(r"\d+(?:\.\d+)?|#", parts[-1]):
        token = parts.pop()
        doses.insert(0, None if token == "#" else float(token))
    if not doses:
        return [{"name": name, "wt_pct": None, "tier": None}]
    split = len(parts) - len(doses) + 1
    codes = ["_".join(parts[:split]), *parts[split:]]
    result = []
    for code, dose in zip(codes, doses, strict=True):
        code = code.replace("CL-C8G3", "CL_C8G3")
        if code == "DGBE":
            tier = "solvent"
        elif code in PRODUCTS or code.startswith(("ComSor", "Collab_")):
            tier = None
        elif sources[code].lower().endswith("synthesized"):
            tier = "synthesized"
        elif sources[code] == "Commercial":
            tier = "commercial"
        else:
            raise ValueError(f"unknown source for {code}")
        result.append({"name": code, "wt_pct": dose, "tier": tier})
    return result


def identity(header, ids):
    key = re.sub(r"_T\d+$", "", header.strip())
    return {"catalog_id": ids[key.removesuffix("_AgedConc")],
            "aged": key.endswith("_AgedConc"), "profile": header.strip()}


def number(value):
    if value is None or str(value).strip() in ("NaN", "#DIV/0!"):
        return None
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(value)
    return v


def timed(value, failures):
    if str(value).strip() in failures:
        return None, "failed"
    t = number(value)
    return t, "missing" if t is None else "observed"


def profiles(sheets, ids, header_row=3):
    """Align by sheet position, since even trial labels can repeat."""
    for col in range(1, max(s.max_column for s in sheets) + 1):
        headers = {s.cell(header_row, col).value for s in sheets}
        if headers == {None}:
            continue
        if len(headers) != 1 or None in headers:
            raise ValueError(f"misaligned profiles in {sheets[0].title}, column {col}")
        yield {"column": col, **identity(headers.pop(), ids)}


def fire_trials(sheets, ids, fuel):
    for profile in profiles(sheets, ids):
        for row in range(4, max(s.max_row for s in sheets) + 1):
            values = [s.cell(row, profile["column"]).value for s in sheets]
            if all(v is None for v in values):
                continue
            flow, expansion, spread, extinction = values
            spread_s, coverage = timed(spread, {"No Cov"})
            time_s, status = timed(extinction, {"No Ext", "no extinct at 4 min."})
            yield {**profile, "fuel": fuel, "row": row, "flow_ml_min": number(flow),
                   "invalid_flow": flow == "#DIV/0!", "expansion": number(expansion),
                   "spread_s": spread_s, "coverage": coverage, "extinction_s": time_s,
                   "extinction": status}


def auxiliary(sheets, ids):
    for index, header, media in [(9, 2, ["air"]), (10, 3, ["heptane", "gasoline",
                                                           "cyclohexane", "Jet-A"])]:
        sheet = sheets[index]
        for profile in profiles([sheet], ids, header):
            values = {name: number(sheet.cell(row, profile["column"]).value)
                      for row, name in enumerate(media, header + 1)}
            yield {**profile, "sheet": sheet.title, "tension_mN_m": values}
    for index in (18, 20):
        times, heights = sheets[index:index+2]
        for profile in profiles([times, heights], ids):
            pairs = [[number(s.cell(row, profile["column"]).value) for s in (times, heights)]
                     for row in range(4, max(times.max_row, heights.max_row) + 1)]
            yield {**profile, "sheet": times.title, "time_min_height_cm": pairs}


def select(catalog, trials, target=TARGET):
    grouped = defaultdict(list)
    for t in trials:
        if t["fuel"] == "gasoline" and not t["aged"]:
            grouped[t["catalog_id"]].append(t)
    for d in catalog:
        key, name = d["catalog_id"], d["name"]
        if name.startswith(("Cap_", "Buckeye ")):
            reason = "reference"
        elif name.endswith("-Saltwater"):
            reason = "saltwater"
        elif not grouped[key]:
            reason = "no_unaged_gasoline_test"
        else:
            reason = "no_complete_pair_in_window"
            eligible = [t for t in grouped[key] if t["flow_ml_min"] is not None
                        and abs(t["flow_ml_min"] - target) <= target * TOLERANCE / TARGET
                        and t["expansion"] is not None and t["extinction"] != "missing"]
            if eligible:
                t = min(eligible, key=lambda r: (abs(r["flow_ml_min"] - target),
                                                 r["column"], r["row"]))
                yield {**t, "eligible_trials": len(eligible),
                       "speed": 0.0 if t["extinction"] == "failed" else 60 / t["extinction_s"],
                       "cost": cost_index(d["components"])}
                continue
        yield {"catalog_id": key, "excluded": reason}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_targets(path, catalog, responses):
    tasks = {name: FoamTask(catalog, responses, name) for name in SCENARIOS}
    fields = ["catalog_id", "flow_ml_min", "expansion", "extinction", "extinction_s",
              "speed", "cost"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["screen_id", "recipe_id", *fields, *tasks])
        recipe_id = 0
        for i, row in enumerate(responses):
            priced = row["cost"] is not None
            values = [task.u(i) if name == "screen" else task.u(recipe_id) if priced else None
                      for name, task in tasks.items()]
            writer.writerow([i, recipe_id if priced else None, *(row[k] for k in fields), *values])
            recipe_id += int(priced)


def prepare(source, out):
    if digest(source) != SOURCE_SHA256:
        raise ValueError("unexpected NRL workbook SHA-256")
    if out.exists():
        raise FileExistsError(out)
    workbook = openpyxl.load_workbook(source, data_only=True)
    sheets = workbook.worksheets
    sources = {r[0].strip(): r[2].strip() for r in list(sheets[1].values)[2:]}
    names = [r[0].strip() for r in list(sheets[4].values)[3:]]
    ids = {name: i for i, name in enumerate(names)}
    if len(ids) != len(names) or len(ids) != 195:
        raise ValueError("unexpected formulation key")
    catalog = [{"catalog_id": i, "name": n, "components": components(n, sources)}
               for n, i in ids.items()]
    trials = [*fire_trials(sheets[22:26], ids, "heptane"),
              *fire_trials(sheets[26:30], ids, "gasoline")]
    aux = list(auxiliary(sheets, ids))
    workbook.close()
    selection = list(select(catalog, trials))
    responses = [r for r in selection if "excluded" not in r]
    exclusions = [r for r in selection if "excluded" in r]
    coverage = {str(target): sum("excluded" not in row for row in select(catalog, trials, target))
                for target in (500, 600, 900, 1000, 1200, 1500, 1800, 2000)}
    manifest = {
        "version": VERSION, "source_sha256": SOURCE_SHA256,
        "source": "https://doi.org/10.1021/acsomega.5c01726.s002",
        "license": "CC BY-NC 4.0", "formulations": len(catalog),
        "fire_rows": Counter(t["fuel"] for t in trials),
        "auxiliary_profiles": Counter(t["sheet"] for t in aux),
        "target_ml_min": TARGET, "tolerance_ml_min": TOLERANCE,
        "coverage_by_flow": coverage, "exclusions": Counter(r["excluded"] for r in exclusions),
        "gasoline": len(responses), "non_extinctions": sum(r["speed"] == 0 for r in responses),
        "recipes": sum(r["cost"] is not None for r in responses),
        "synthetic_prices": PRICES, "scenarios_pool_weight_gated": SCENARIOS, "sha256": {},
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "private").mkdir()
    for name, data in [("catalog.json", catalog), ("private/fire.json", trials),
                       ("private/auxiliary.json", aux), ("private/responses.json", responses),
                       ("private/exclusions.json", exclusions)]:
        write_json(out / name, data)
        manifest["sha256"][name] = digest(out / name)
    targets = "private/targets.csv"
    write_targets(out / targets, catalog, responses)
    manifest["sha256"][targets] = digest(out / targets)
    write_json(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=Path("prepared/nrl-v1"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.out), indent=2))
