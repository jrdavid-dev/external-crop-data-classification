"""Read-only inventory of crop labels in the project's local source files."""

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet
import pyogrio

from crop_pipeline.sources.cropharvest import resolve_observation_year
from crop_pipeline.sources.francecrops import DEFAULT_REVISION
from crop_pipeline.sources.sen4agrinet import CROP_CODES

ALIASES = {
    "Carrot": "carrot|carrots|carotte|bospeen|waspeen|winterpeen",
    "Cabbage": "cabbage|white cabbage|red cabbage|savoy cabbage|chou|rodekool|savooiekool|spitskool|witte kool",
    "Potato": "potato|potatoes|white potato|table potato|pomme de terre|pomme de terre de consommation|pomme de terre féculière|aardappelen",
    "Lettuce": "lettuce|laitue|laitue / batavia / feuille de chêne|sla, ijsberg-|sla, overig",
    "Broccoli": "broccoli|brocoli|brocolli",
    "Cauliflower": "cauliflower|chou-fleur|chou fleur|bloemkool",
    "Chinese cabbage": "chinese cabbage|pechay baguio|wombok (chinese cabbage)|wombok|napa cabbage|chou chinois|chinese kool",
    "Radish": "radish|radis|radijs",
    "Beetroot": "beetroot|red beet|betterave rouge|kroten/rode bieten",
    "Onion": "onion|onions|oignon|uien",
    "Leek": "leek|leeks|poireau|prei",
    "Beans": "bean|beans|beans (undiff)|bush bean|dry bean|snap bean|green bean|runner bean|haricot / flageolet|bonen|pronkbonen|stamsperziebonen (=stamslabonen)|stoksnijbonen en stokslabonen",
}
TARGETS = tuple(ALIASES)
AMBIGUOUS = {
    "betterave non fourragere / bette", "beetroot / chard", "beet / chard",
    "cauliflower and brocoli", "cauliflower and broccoli", "oignon / echalote", "pechay", "paksoi",
    "vegetables", "autre legume ou fruit annuel", "autre legume ou fruit perenne",
}
GROUP = ["dataset", "region", "year"]
DETAIL = GROUP + ["source_code", "source_label", "crop", "label_status", "count"]


def normalize(label):
    plain = unicodedata.normalize("NFKD", str(label or "").casefold())
    return " ".join("".join(c for c in plain if not unicodedata.combining(c)).split())


LABEL_TO_CROP = {normalize(alias): crop for crop, aliases in ALIASES.items()
                 for alias in aliases.split("|")}


def classify(label, dutch=False):
    """Match explicit names and keep mixed labels available for review."""
    name = normalize(label)
    if dutch:
        name = re.sub(r", (?:productie|zaden en opkweekmateriaal)$", "", name)
        name = re.sub(r"^(aardappelen|uien|prei|bonen|bloemkool), .+$", r"\1", name)
    if name in LABEL_TO_CROP:
        return LABEL_TO_CROP[name], "Target"
    if name in AMBIGUOUS or name.startswith("overige niet genoemde"):
        return None, "Ambiguous"
    return None, "Other source label" if name else "Unlabelled"


def properties(path):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    return (feature["properties"] for feature in data["features"])


def dutch_2020(path, excluded=frozenset()):
    frame = pyogrio.read_dataframe(
        f"/vsizip/{path.resolve()}/NL_2020_EC21.shp",
        columns=["objectid", "gewascode", "gewas"], read_geometry=False,
    ).fillna("")
    return Counter(("Netherlands", 2020, str(code), label)
                   for identifier, code, label in frame[["objectid", "gewascode", "gewas"]].itertuples(index=False, name=None)
                   if ("eurocrops", 2020, str(identifier)) not in excluded)


def dutch_2021(path, excluded=frozenset()):
    table = parquet.read_table(path, columns=["cropfield", "original_code", "original_name"])
    return Counter(("Netherlands", 2021, str(code or ""), label or "")
                   for identifier, code, label in zip(*(column.to_pylist() for column in table.columns), strict=True)
                   if ("eurocrops", 2021, str(identifier)) not in excluded)


def francecrops(path, excluded=frozenset()):
    classes = {row["y"]: (row["class_code"], row["class_name_fr"])
               for row in parquet.read_table(path / "class_map.parquet").to_pylist()}
    labels = parquet.read_table(path / "metadata.parquet", columns=["parcel_id", "y"])
    return Counter(("Mainland France", 2022, *classes[code]) for identifier, code in zip(*(column.to_pylist() for column in labels.columns), strict=True)
                   if ("francecrops", 2022, str(identifier)) not in excluded)


def cropharvest(path, excluded=frozenset()):
    counts = Counter()
    years = {}
    handled_ids = {identifier for source, _, identifier in excluded if source == "cropharvest"}
    for row in properties(path):
        if f"{row['dataset']}:{row['index']}" in handled_ids:
            continue
        dates = (row["collection_date"], row["export_end_date"])
        if dates not in years:
            years[dates] = resolve_observation_year(*dates)["year"] or "Unknown"
        counts[row["dataset"], years[dates], "", row["label"] or ""] += 1
    return counts


def sen4agrinet(path, excluded=frozenset()):
    """Read one bounded inventory and collapse repeated fragments of a parcel."""
    receipt = json.loads(path.read_text())
    unique = set()
    for entry in receipt["inventories"]:
        archived = Path(entry["path"])
        local = path.parent / "fields" / archived.parent.name / archived.name
        for row in properties(local):
            if ("sen4agrinet", row["year"], row["partition_group"]) in excluded:
                continue
            unique.add((row["country"], row["year"], str(row["crop_code"]),
                        row["crop"], row["partition_group"]))
    return Counter(record[:4] for record in unique)


def paoay_observations(path, excluded):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = {(row["observation_id"], row["observation_date"], row["observed_crop"])
                for row in csv.DictReader(stream)
                if row["observation_id"] and row["observation_date"] and row["observed_crop"]}
    return Counter(("Paoay, Atok", pd.Timestamp(date).year, "", crop) for _, date, crop in rows)


def paoay_notes(path, excluded=frozenset()):
    """Count reference areas mentioning a label, separately from field observations."""
    names = sorted({alias for aliases in ALIASES.values() for alias in aliases.split("|")}
                   | {"celery", "ornamental flowers"}, key=lambda name: (-len(name), name))
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b", re.IGNORECASE)
    with path.open(newline="", encoding="utf-8") as stream:
        mentions = {}
        for row in csv.DictReader(stream):
            for match in pattern.finditer(row["original_notes"]):
                label = match.group()
                crop = classify(label)[0] or normalize(label)
                mentions.setdefault((row["reference_id"], crop), label)
    return Counter(("Paoay, Atok", "Undated context", "", label)
                   for label in mentions.values())


def inventory(root, excluded=frozenset()):
    """Return source coverage, all 12 crop counts per group, and native-label counts."""
    root = Path(root)
    external = root / "data/source_datasets"
    work = root / "data/pipeline_workspace"
    france = work / "francecrops/source_metadata" / DEFAULT_REVISION / "data/protocol"
    sen_receipts = sorted((work / "imagery_collection_records/sen4agrinet_references").glob(
        "releases/*/inventories/*/bounded/*/completed_inventory.json"))
    sen_path = max(sen_receipts, key=lambda p: json.loads(p.read_text())["files_scanned"],
                   default=work / "imagery_collection_records/sen4agrinet_references/completed_inventory.json")
    paoay = work / "paoay_application/field_review/bundles/929cda2b0290abe9b68e"
    sources = [
        ("EuroCrops", external / "eurocrops_original_downloads/NL_2020.zip", dutch_2020, "Dutch annual parcel rows", TARGETS),
        ("EuroCrops V2", external / "eurocrops_v2/NL_2021.parquet", dutch_2021, "Dutch annual parcel rows", TARGETS),
        ("FranceCrops", france / "metadata.parquet", lambda p, ids: francecrops(p.parent, ids), "20-class benchmark rows", TARGETS),
        ("CropHarvest", external / "cropharvest/labels.geojson", cropharvest, "Label features, grouped by campaign", TARGETS),
        ("Sen4AgriNet", sen_path, sen4agrinet, "Parcel groups in largest saved bounded inventory", tuple(crop for crop in TARGETS if crop.lower() in CROP_CODES)),
        ("California DWR", external / "california_dwr/carrot_2023.geojson",
         lambda p, ids: Counter((f"California / {r['COUNTY']}", 2023, r["MAIN_CROP"],
                            "carrot" if r["MAIN_CROP"] == "T6" else "") for r in properties(p)
                            if ("california_dwr", 2023, str(r.get("UniqueID"))) not in ids),
         "Carrot-only extract features", ("Carrot",)),
        ("Denmark Marker", external / "denmark_marker/cabbage_2023.geojson",
         lambda p, ids: Counter(("Denmark", r["year"], r.get("source_class_code", ""), r["crop"])
                           for r in properties(p)
                           if ("denmark_marker", r["year"], str(r.get("parcel_id"))) not in ids), "Cabbage-only extract features", ("Cabbage",)),
        ("Paoay dated observations", paoay / "observations_snapshot.csv", paoay_observations,
         "Dated crop observation records in frozen field review", TARGETS),
        ("Paoay reference notes", paoay / "calendar_snapshot.csv", paoay_notes,
         "Reference areas mentioning a crop name in frozen notes", TARGETS),
    ]
    coverage, summary, details = [], [], []
    for dataset, path, read, unit, supported in sources:
        available = path.is_file() and (dataset != "FranceCrops" or (france / "class_map.parquet").is_file())
        records = read(path, excluded) if available else {}
        coverage.append((dataset, unit, "Available" if available else "Missing",
                         sum(records.values()) if available else None, str(path.relative_to(root))))
        groups = {}
        named_regions = set()
        for (region, year, code, label), count in records.items():
            crop, status = classify(label, dutch=dataset.startswith("EuroCrops"))
            group = groups.setdefault((region, year), Counter())
            if label:
                named_regions.add(region)
            if crop:
                group[crop] += count
            details.append((dataset, region, year, code, label, crop, status, count))
        if not groups:
            region = "Paoay, Atok" if dataset.startswith("Paoay") else "Unknown"
            groups[region, "Unknown"] = Counter()
        for (region, year), counts in groups.items():
            for crop in TARGETS:
                status = "Found" if counts[crop] else "No explicit match"
                count = counts[crop]
                if not available:
                    status, count = "Missing source", None
                elif crop not in supported or (dataset == "CropHarvest" and region not in named_regions):
                    status, count = "Outside extract scope", None
                elif not records:
                    status = "No records"
                summary.append((dataset, region, year, crop, count, status))
    sources_frame = pd.DataFrame(coverage, columns=["dataset", "count_unit", "availability", "records", "path"])
    summary_frame = pd.DataFrame(summary, columns=GROUP + ["crop", "count", "status"])
    summary_frame["count"] = summary_frame["count"].astype("Int64")
    return sources_frame, summary_frame.sort_values(GROUP), pd.DataFrame(details, columns=DETAIL)


def remaining_counts(root, totals, excluded):
    """Keep the original groups and coverage when all their rows were handled."""
    _, remaining, _ = inventory(root, excluded)
    keys = GROUP + ["crop"]
    table = totals.merge(remaining[keys + ["count"]].rename(columns={"count": "remaining"}),
                         on=keys, how="left", validate="one_to_one")
    table["remaining"] = table["remaining"].fillna(0).where(table["count"].notna())
    table["already_handled"] = table["count"] - table["remaining"]
    return table
