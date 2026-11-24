"""Download and parse the Open Food Facts taxonomies used by the rule baseline.

Two sources, both from the openfoodfacts-server repository (pinned commit):

  * Config_off.pm      - the table OFF itself uses to compute NOVA:
                         "ingredients/en:maltodextrin" => 4, "additives/en:e322" => 4 ...
  * taxonomy .txt files - names and synonyms for every ingredient / additive,
                         and the parent -> child tree ("sunflower oil" is a
                         "vegetable oil").

From these we build one lookup:  english term -> (NOVA group, canonical tag).

Taxonomy file format (blocks separated by blank lines):
    < en: vegetable oil            parent line(s)
    en: sunflower oil, sunflower   names in English, comma separated
    fr: huile de tournesol         names in other languages (ignored)
    nova:en: 4                     property lines  (name:lang: value)
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from labellens.utils import REPO_ROOT, load_config

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slug(name: str) -> str:
    """OFF-style tag id: 'Vegetable oil' -> 'vegetable-oil', 'E322(i)' -> 'e322-i'."""
    return _NON_ALNUM.sub("-", name.lower()).strip("-")


def term_key(name: str) -> str:
    """Form used for text matching: lowercase words separated by single spaces."""
    return _NON_ALNUM.sub(" ", name.lower()).strip()


@dataclass
class Entry:
    names: list[str]                                  # English names, first is canonical
    parents: list[str] = field(default_factory=list)  # parent slugs
    props: dict[str, str] = field(default_factory=dict)

    @property
    def tag(self) -> str:
        return slug(self.names[0])


_NAME_LINE = re.compile(r"^en:\s*(.+)$")
_PARENT_LINE = re.compile(r"^<\s*en:\s*(.+)$")
_PROP_LINE = re.compile(r"^([a-z_]+):en:\s*(.+)$")


def parse_taxonomy(text: str) -> dict[str, Entry]:
    """Parse one taxonomy file into {slug: Entry}. Every English synonym's slug
    points at the same Entry, because parent lines may use any synonym."""
    entries: dict[str, Entry] = {}
    for block in re.split(r"\n\s*\n", text):
        names, parents, props = [], [], {}
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if m := _PARENT_LINE.match(line):
                parents.append(slug(m.group(1)))
            elif m := _NAME_LINE.match(line):
                # "\," is an escaped comma inside a name, not a separator.
                parts = re.split(r"(?<!\\),", m.group(1))
                names.extend(p.replace("\\,", ",").strip() for p in parts if p.strip())
            elif m := _PROP_LINE.match(line):
                props[m.group(1)] = m.group(2).strip()
        if not names:
            continue  # stopword/synonym header blocks and non-English-only entries
        entry = Entry(names, parents, props)
        for name in names:
            entries.setdefault(slug(name), entry)
    return entries


_RULE = re.compile(r'"(categories|ingredients|additives)/en:([^"]+)"\s*=>\s*([1-4])')


def parse_nova_rules(config_text: str) -> dict[str, dict[str, int]]:
    """Extract OFF's NOVA table from Config_off.pm ->
    {"ingredients": {tag: group}, "additives": {...}, "categories": {...}}."""
    start = config_text.index("$options{nova_groups_tags}")
    end = config_text.index("};", start)
    rules: dict[str, dict[str, int]] = {"categories": {}, "ingredients": {}, "additives": {}}
    for kind, tag, group in _RULE.findall(config_text[start:end]):
        # Whitespace between tokens can include newlines in the Perl source;
        # the regex's \s* already covers that.
        rules[kind][tag] = max(int(group), rules[kind].get(tag, 0))
    return rules


def effective_groups(entries: dict[str, Entry], rules: dict[str, int]) -> dict[int, tuple[int, str]]:
    """NOVA group for every entry, inherited down the tree.

    An entry's group is the max of: its own rule, its own 'nova' property, and
    its parents' groups. So "sunflower oil" inherits 3 from "vegetable oil".
    Returns {id(entry): (group, tag that supplied it)}.
    """
    result: dict[int, tuple[int, str]] = {}

    def resolve(entry: Entry, seen: frozenset) -> tuple[int, str]:
        if id(entry) in result:
            return result[id(entry)]
        best = (0, "")
        for name in entry.names:
            g = rules.get(slug(name), 0)
            if g > best[0]:
                best = (g, slug(name))
        prop = entry.props.get("nova", "")
        if prop.isdigit() and int(prop) > best[0]:
            best = (int(prop), entry.tag)
        for parent in entry.parents:
            parent_entry = entries.get(parent)
            if parent_entry is not None and id(parent_entry) not in seen:  # cycle guard
                inherited = resolve(parent_entry, seen | {id(entry)})
                if inherited[0] > best[0]:
                    best = inherited
        result[id(entry)] = best
        return best

    for entry in entries.values():
        resolve(entry, frozenset())
    return result


def build_marker_lookup(
    ingredients: dict[str, Entry],
    additive_classes: dict[str, Entry],
    additives: dict[str, Entry],
    rules: dict[str, dict[str, int]],
) -> tuple[dict[str, tuple[int, str]], dict]:
    """term -> (NOVA group, tag). Only groups 3 and 4 are markers: a product
    starts at group 1 and markers can only raise it."""
    lookup: dict[str, tuple[int, str]] = {}

    def add(entries: dict[str, Entry], rule_table: dict[str, int]) -> None:
        groups = effective_groups(entries, rule_table)
        for entry in {id(e): e for e in entries.values()}.values():
            group, tag = groups[id(entry)]
            if group < 3:
                continue
            for name in entry.names:
                key = term_key(name)
                if key and group > lookup.get(key, (0, ""))[0]:
                    lookup[key] = (group, tag)

    # OFF files additive classes ("emulsifier", "colour") under "ingredients/" in
    # its rule table, so both taxonomies are matched against the ingredient rules.
    add(ingredients, rules["ingredients"])
    add(additive_classes, rules["ingredients"])
    add(additives, rules["additives"])

    known = set(ingredients) | set(additive_classes)
    stats = {
        "terms": len(lookup),
        "terms_group_3": sum(g == 3 for g, _ in lookup.values()),
        "terms_group_4": sum(g == 4 for g, _ in lookup.values()),
        "ingredient_rules": len(rules["ingredients"]),
        "ingredient_rules_not_in_taxonomy": sorted(t for t in rules["ingredients"] if t not in known),
        "additive_rules": len(rules["additives"]),
        "additive_rules_not_in_taxonomy": sorted(t for t in rules["additives"] if t not in additives),
        "category_rules_unusable_from_text": len(rules["categories"]),
    }
    return lookup, stats


def taxonomy_dir(cfg: dict) -> Path:
    return REPO_ROOT / cfg["taxonomy"]["dir"]


def download(cfg: dict | None = None, force: bool = False) -> Path:
    """Fetch the pinned taxonomy files (about 4.5 MB) if not already present."""
    cfg = cfg or load_config("data.yaml")
    tax = cfg["taxonomy"]
    out_dir = taxonomy_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    for local, remote in tax["files"].items():
        target = out_dir / local
        if target.exists() and not force:
            continue
        url = f"{tax['base_url']}/{tax['commit']}/{remote}"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, target)
    return out_dir


def load_marker_lookup(cfg: dict | None = None) -> tuple[dict[str, tuple[int, str]], dict]:
    cfg = cfg or load_config("data.yaml")
    d = download(cfg)

    def read(name: str) -> str:
        return (d / name).read_text(encoding="utf-8")

    rules = parse_nova_rules(read("Config_off.pm"))
    return build_marker_lookup(
        parse_taxonomy(read("ingredients.txt")),
        parse_taxonomy(read("additives_classes.txt")),
        parse_taxonomy(read("additives.txt")),
        rules,
    )


def load_additive_classes(cfg: dict | None = None) -> dict[str, list[str]]:
    """e-number tag -> its functional classes, e.g. 'e322' -> ['antioxidant', 'emulsifier'].
    Used later to attach plain-language notes to explanations."""
    cfg = cfg or load_config("data.yaml")
    d = download(cfg)
    out: dict[str, list[str]] = {}
    for entry in parse_taxonomy((d / "additives.txt").read_text(encoding="utf-8")).values():
        classes = entry.props.get("additives_classes")
        if classes:
            out[entry.tag] = [c.strip().removeprefix("en:") for c in classes.split(",")]
    return out
