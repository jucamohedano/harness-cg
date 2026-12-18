"""Offline adaptive finance. Pass the original base manifest to replay the first cohort;
otherwise resample that cohort from the recipe domain without private inputs."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace

SYN = Path(__file__).resolve().parents[2] / "environments/synthetic"
PINS = {
    "loogle_v2/loogle_v2_synth/finance.py": "29351bd6939f18cba8ec890050c73dc5ca3564b059efdace5d8f94487f4e843a",
    "loogle_v2/loogle_v2_synth/scoring.py": "3ef87098b737ead096da23b0df4c32edb3ab0cb6fa3cd786617bc3566a6e0108",
    "loogle_v2/loogle_v2_synth/textbank.py": "ebd75c7793642f8222f8174f1737af5acfc8f7fc45cbf83ab13fe8aafadc75fe",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_hash(*parts):
    # Pure upstream helper for the synthetic filing header, copied to avoid loading oracles.
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8", "ignore"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest()[:8], "big")


def load_generators():
    # Isolate the synthetic dependency shims from other builders in this process.
    def relevant(name):
        return name.split(".")[0] in ("loogle_v2_synth", "synth_common")

    saved = {k: v for k, v in sys.modules.items() if relevant(k)}
    for key in saved:
        del sys.modules[key]
    try:
        return _load()
    finally:
        for key in list(sys.modules):
            if relevant(key):
                del sys.modules[key]
        sys.modules.update(saved)


def _load():
    for path, sha in PINS.items():
        if digest((SYN / path).read_bytes()) != sha:
            raise ValueError(f"upstream source mismatch: {path}")
    # Skip training-stack initializers. Only the passive result record and hash are used.
    pkg = sys.modules["loogle_v2_synth"] = ModuleType("loogle_v2_synth")
    pkg.__path__ = [str(SYN / "loogle_v2/loogle_v2_synth")]
    sys.modules["synth_common"] = ModuleType("synth_common")
    sys.modules["synth_common.envkit"] = SimpleNamespace(Generated=SimpleNamespace)
    sys.modules["synth_common.oracle"] = SimpleNamespace(
        stable_hash=stable_hash, FakeSubLM=None, ReadModel=None, refuse_aggregate=None, rng_for=None, wants_json=None
    )
    from loogle_v2_synth import finance

    # Only widen the file-count draw in the private module. The upstream 3
    # becomes 6; 4- and 5-issuer native draws are unchanged. No source edits.
    class FilingRandom(random.Random):
        def choices(self, population, weights=None, **kw):
            if population == [3, 4, 5] and weights == [2, 3, 5]:
                population = [6, 4, 5]
            return super().choices(population, weights, **kw)

    finance.random = SimpleNamespace(Random=FilingRandom)
    from loogle_v2_synth.finance import FinParams, generate_finance
    from loogle_v2_synth.scoring import score_answer

    return generate_finance, FinParams(filing_kchars=(12, 12)), score_answer


MODES = ("complementary", "selective", "staged")
SITES = (
    "harbor",
    "airfield",
    "orchard",
    "lakeside",
    "hilltop",
    "riverside",
    "quarry",
    "summit",
    "valley",
    "vineyard",
    "downtown",
    "uptown",
    "crossroads",
    "canyon",
    "prairie",
    "waterfront",
)
# Each predicate has two pairs of contrasting clauses, affirmative first.
# All filings mention both outcomes. Only the site named in the criterion counts.
RULES = (
    (
        "holds legal title to the {} warehouse",
        ("our company is the registered owner", "we rent from the registered owner"),
        ("the deed is in our name", "the deed is still held by our landlord"),
    ),
    (
        "can cancel the {} service agreement without cause",
        ("we can terminate at will", "we can exit only for material breach"),
        ("we need give no reason to cancel", "we must document default to cancel"),
    ),
    (
        "bears the cost of structural repairs at the {} facility",
        ("we pay for all structural work", "the property owner alone pays for structural work"),
        ("structural bills are for our account", "our maintenance burden excludes structural repairs"),
    ),
    (
        "has already received final clearance to expand the {} plant",
        ("the regulator issued its final expansion permit", "a permit application is still under review"),
        ("expansion received unconditional approval", "only preliminary consent was granted"),
    ),
    (
        "must pay a minimum fee even if no shipments use the {} terminal",
        ("a standing fee applies even in idle periods", "charges accrue only on actual shipments"),
        ("zero volume still triggers a base charge", "we pay nothing in months without shipments"),
    ),
    (
        "can recover the entire {} security deposit after full performance",
        ("full compliance earns a complete refund", "an administration fee is retained even on compliance"),
        ("after all duties are met every dollar is returned", "a portion is unconditionally nonrefundable"),
    ),
    (
        "has pledged the {} machinery as collateral for an outstanding loan",
        ("our equipment secures an unpaid loan", "the equipment is free of liens and pledges"),
        (
            "a current loan is backed by the machines",
            "the lender released its only lien on payoff and no pledges remain",
        ),
    ),
    (
        "must source all electricity at the {} site from one supplier",
        ("the contract bars power purchases from other suppliers", "we may split orders across utilities"),
        ("one utility has exclusive supply rights", "the preferred utility has no exclusive rights"),
    ),
    (
        "has begun commercial production at the {} mill",
        ("regular output for sale has started", "operations are still limited to trial runs"),
        ("the first commercial batch is complete", "no output for sale has yet been made"),
    ),
    (
        "can transfer the {} license without the licensor’s permission",
        ("we can assign it on notice alone", "prior written consent is mandatory for assignment"),
        ("the licensor has no right to block a transfer", "an assignment needs the licensor’s signoff"),
    ),
    (
        "is insured against flood damage at the {} store",
        ("our current policy covers inundation", "flood loss is expressly excluded from all our policies"),
        ("a flood rider is already in force", "flood cover is only proposed and not yet effective"),
    ),
    (
        "has an enforceable right to buy the {} office at a fixed price",
        ("a binding purchase option locks in the price", "the option price will be set by a future appraisal"),
        ("we can compel a sale at a price fixed today", "a fixed-price proposal remains nonbinding"),
    ),
)


def disclosures(j, channel, flags, domain, sites):
    rng = random.Random(f"{domain}/{j}/notes/{channel}")
    # Pair two distinct concepts and sites. Each channel cycles through all
    # 12 predicates and 96 distinct predicate/site combinations.
    rule = (j % 12 + j // 12 + (2 + j // 12) * channel) % 12
    site = sites[2 * (j // 12) + channel]
    criterion, *variants = RULES[rule]
    distractors = rng.sample([s for s in sites if s != site], len(flags))
    notes = []
    for flag, other in zip(flags, distractors, strict=True):
        yes, no = rng.choice(variants)
        clauses = [(site, yes if flag else no), (other, no if flag else yes)]
        rng.shuffle(clauses)
        notes.append("; ".join(f"{s.title()}: {text}" for s, text in clauses) + ".")
    return criterion.format(site), notes


def corpus(j, result, domain):
    sites = SITES if j < 96 else SITES + ("meadow", "delta", "cedar", "oakwood", "bayview", "eastgate")
    filings = result.hidden["filings"]
    n = len(filings)
    if n not in (4, 5, 6):
        raise ValueError("unexpected file count")
    rng = random.Random(f"{domain}/{j}/labels")
    while True:
        a, b = ([bool(rng.getrandbits(1)) for _ in range(n)] for _ in range(2))
        if len(set(zip(a, b, strict=True))) == 4:
            break
    first, notes_a = disclosures(j, 0, a, domain, sites)
    second, notes_b = disclosures(j, 1, b, domain, sites)
    (year,) = {f["fy"] for f in filings}
    blocks = result.context.split("\n<FILE: ")[1:]
    if len({f["co"] for f in filings}) != n:
        raise ValueError("need different issuers")
    assets, liabilities, ratios = [], [], []
    for i, (filing, block, na, nb) in enumerate(zip(filings, blocks, notes_a, notes_b, strict=True)):
        if not block.startswith(filing["file"] + ">\n") or not re.search(
            rf"For the fiscal year ended December 31,? +{year}\b", block
        ):
            raise ValueError("filing order or date mismatch")
        row = {}
        for metric in ("TotalAssets", "TotalLiabilities", "CurrentAssets", "CurrentLiabilities"):
            (fact,) = [
                f
                for f in result.hidden["facts"].values()
                if f["f"] == i and f["src"] == "BS" and f["m"] == metric and f["scale"] == "table"
            ]
            # Read displayed amounts in thousands and check against native facts in millions.
            nums = re.findall(r"[0-9][0-9,]*(?:\.[0-9]+)?", fact["lab"])
            scale = 1 if filing["unit"] == "thousands" else 1000
            amounts = [Decimal(x.replace(",", "")) * scale for x in nums]
            if fact["lab"] not in block or len(amounts) != 2 or amounts != [Decimal(str(x)) * 1000 for x in fact["v"]]:
                raise ValueError((j, i, metric))
            by_year = dict(zip(fact["y"], amounts, strict=True))
            if set(by_year) != {year, year - 1} or by_year[year] != int(by_year[year]):
                raise ValueError("misaligned year or fraction of a thousand")
            row[metric] = int(by_year[year])
        ta, tl, ca, cl = (row[k] for k in ("TotalAssets", "TotalLiabilities", "CurrentAssets", "CurrentLiabilities"))
        if not (ta > ca > 0 and tl > cl > 0):
            raise ValueError("nonpositive amount")
        assets.append(ta - ca)
        liabilities.append(tl - cl)
        ratios.append(Fraction(ca, cl))
        blocks[i] += (
            f"\nSupplement at fiscal year-end {year}\nDisclosure A: {na}\nDisclosure B: {nb}\n"
            f"Schedule (USD thousands): total_assets={ta}; current_assets={ca}; "
            f"total_liabilities={tl}; current_liabilities={cl}\n"
        )
    if any(len(set(xs)) != len(filings) for xs in (assets, liabilities, ratios)):
        raise ValueError("non-unique values or ranking tie")
    block, mode = divmod(j, 3)
    liab = "noncurrent liabilities (total liabilities minus current liabilities)"
    asset = "noncurrent assets (total assets minus current assets)"
    base, extra = (liabilities, assets) if block % 2 == 0 else (assets, liabilities)
    base_desc, extra_desc = (liab, asset) if block % 2 == 0 else (asset, liab)
    single = mode == 0 and block % 4 < 2
    q = f"Criterion A: the company {first}.\n"
    if not single:
        q += f"Criterion B: the company {second}.\n"
    if mode == 2:
        q += (
            "Review Disclosure B only for companies eligible under A. Do not send unrelated B "
            "disclosures for review. Keep original zero-based file IDs. "
        )
    elif not single:
        q += "Both disclosures may be reviewed independently for all companies. "
    q += f"What is the sum of {base_desc} for all companies meeting "
    if mode == 0:
        q += "A?" if single else "both A and B?"
        v = sum(base[i] for i in range(n) if a[i] and (single or b[i]))
    else:
        q += f"A, plus an additional adjustment of {extra_desc} for each company meeting both A and B?"
        v = sum(base[i] + b[i] * extra[i] for i in range(n) if a[i])
    # Verify no other distinct choice of included terms gives the same answer.
    possibilities = [0]
    for x, y in zip(base, extra, strict=True):
        terms = (0, x) if mode == 0 else (0, x, x + y)
        possibilities = [s + t for s in possibilities for t in terms]
    if possibilities.count(v) != 1:
        raise ValueError(f"non-unique reference at {j}")
    suffix = f" Use the schedules at fiscal year-end {year}. Answer in thousands of US dollars, digits only."
    ctx = "".join("\n<FILE: " + block for block in blocks)
    return ctx, q + suffix, str(v), dict(a=a, b=b)


RECIPE = Path(__file__).with_name("recipes") / "managed_finance.json"


def generate(recipe, legacy=None):
    gen, params, score = load_generators()
    draws = {True: 0, False: 0}
    seen = set()
    for j in sorted(recipe["launch_order"]):
        base = j < 96
        replay = base and legacy is not None
        domain = legacy["domain"] if replay else recipe["domain"] + ("/base" if base else "")
        while draws[base] < 10000:
            draws[base] += 1
            seed = legacy["cases"][j]["synth_seed"] if replay else digest(f"{domain}/{draws[base]}".encode())
            result = gen(dict(synth_split="train", synth_seed=seed, _kind="rank"), params)
            if not replay and len(result.hidden["filings"]) != 4 + (j // 3 + j % 3) % 3:
                continue
            try:
                ctx, q, gold, flags = corpus(j, result, domain)
            except ValueError as exc:
                if replay or not str(exc).startswith(
                    ("filing order or date mismatch", "need different issuers", "non-unique reference")
                ):
                    raise
                continue
            if gold in seen or gold in ctx.replace(",", "") or q in seen or ctx in seen:
                if replay:
                    raise ValueError("duplicate or exposed reference")
                continue
            break
        else:
            raise ValueError("draw budget exhausted")
        seen.update((gold, q, ctx))
        if not gold.isdigit() or score(gold, gold, "QA", []) != 1:
            raise ValueError("bad reference")
        yield (
            dict(
                task_id=j,
                mode=MODES[j % 3],
                family="finance",
                question=q,
                context=ctx,
                grade=dict(gold_answer=gold, answer_type="QA", options=[]),
            ),
            seed,
            len(flags["a"]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    parser.add_argument("--base-manifest", type=Path)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_bytes())
    legacy = json.loads(args.base_manifest.read_bytes()) if args.base_manifest else None
    root = args.output_dir
    os.umask(0o077)
    (root / "cases").mkdir(parents=True)
    rows = []
    for case, seed, n in generate(recipe, legacy):
        j = case["task_id"]
        path = f"cases/{j:02d}.json"
        data = (json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n").encode()
        (root / path).write_bytes(data)
        rows.append(dict(task_id=j, mode=case["mode"], path=path, sha256=digest(data), filings=n, synth_seed=seed))
    k = recipe["samples_per_task"]
    order = [k * j + i for j in recipe["launch_order"] for i in range(k)]
    plan = dict(recipe, family="finance", cases=rows, attempts=len(order), execution_order=order)
    with (root / "plan.json").open("x") as out:
        json.dump(plan, out, indent=2)


if __name__ == "__main__":
    main()
