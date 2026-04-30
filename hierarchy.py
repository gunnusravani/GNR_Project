"""
WordNet Hierarchy Builder for Open-Vocabulary Segmentation
==========================================================
Constructs a clean parent-child label tree using WordNet hypernym relations
AND part-meronym (part-of) relations for segmentation-aware hierarchies.

Improvements over v1:
  - Multi-sense synset scoring (avoids first-sense bias)
  - Part-of (meronym) edges with priority over hypernym edges
  - Improved parent search: returns nearest non-abstract ancestor
  - Fallback parent assignment with clear logging
  - Detailed debug logging per label

Usage:
    pip install nltk
    python wordnet_hierarchy.py

    Or import and call build_hierarchy(labels) directly.
"""

import json
from collections import defaultdict

# ── NLTK / WordNet setup ─────────────────────────────────────────────────────
try:
    import nltk
    from nltk.corpus import wordnet as wn
except ImportError:
    raise ImportError("Run: pip install nltk")

for resource in ("wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


# ── Configurable thresholds ──────────────────────────────────────────────────

# Synset names that are considered too abstract for visual segmentation
ABSTRACT_SYNSETS = {
    "entity.n.01", "physical_entity.n.01", "abstraction.n.06",
    "object.n.01", "whole.n.02", "artifact.n.01", "matter.n.03",
    "substance.n.01", "causal_agent.n.01", "living_thing.n.01",
    "organism.n.01", "thing.n.12",
}

# Hard-coded "best synset" overrides for visually ambiguous labels
# (matches how ADE20K / COCO authors typically annotate)
SYNSET_OVERRIDES: dict[str, str] = {
    "car":        "car.n.01",
    "person":     "person.n.01",
    "dog":        "dog.n.01",
    "cat":        "cat.n.01",
    "animal":     "animal.n.01",
    "vehicle":    "vehicle.n.01",
    "wheel":      "wheel.n.01",
    "door":       "door.n.01",
    "head":       "head.n.01",
    "arm":        "arm.n.01",
    "leg":        "leg.n.01",
    "eye":        "eye.n.01",
    "window":     "window.n.01",
    "tree":       "tree.n.01",
    "building":   "building.n.01",
    "sky":        "sky.n.01",
    "road":       "road.n.01",
    "floor":      "floor.n.01",
    "wall":       "wall.n.01",
    "chair":      "chair.n.01",
    "table":      "table.n.02",  # .n.02 = furniture sense
    "bus":        "bus.n.01",
    "truck":      "truck.n.01",
    "bicycle":    "bicycle.n.01",
    "motorcycle": "motorcycle.n.01",
    "airplane":   "airplane.n.01",
    "boat":       "boat.n.01",
    "bird":       "bird.n.01",
    "horse":      "horse.n.01",
    "cow":        "cow.n.01",
    "sheep":      "sheep.n.01",
    "elephant":   "elephant.n.01",
    "bear":       "bear.n.01",
    "zebra":      "zebra.n.01",
    "giraffe":    "giraffe.n.01",
    "backpack":   "backpack.n.01",
    "umbrella":   "umbrella.n.01",
    "handbag":    "bag.n.01",
    "tie":        "necktie.n.01",
    "suitcase":   "suitcase.n.01",
    "frisbee":    "frisbee.n.01",
    "skis":       "ski.n.01",
    "snowboard":  "snowboard.n.01",
    "sports ball":"ball.n.01",
    "kite":       "kite.n.02",
    "baseball bat":"baseball_bat.n.01",
    "baseball glove":"baseball_glove.n.01",
    "skateboard": "skateboard.n.01",
    "surfboard":  "surfboard.n.01",
    "tennis racket":"tennis_racket.n.01",
    "bottle":     "bottle.n.01",
    "wine glass": "wineglass.n.01",
    "cup":        "cup.n.01",
    "fork":       "fork.n.01",
    "knife":      "knife.n.01",
    "spoon":      "spoon.n.01",
    "bowl":       "bowl.n.01",
    "banana":     "banana.n.01",
    "apple":      "apple.n.01",
    "sandwich":   "sandwich.n.01",
    "orange":     "orange.n.01",
    "broccoli":   "broccoli.n.01",
    "carrot":     "carrot.n.01",
    "pizza":      "pizza.n.01",
    "donut":      "doughnut.n.02",
    "cake":       "cake.n.03",
    "couch":      "sofa.n.01",
    "potted plant":"pot_plant.n.01",
    "bed":        "bed.n.01",
    "toilet":     "toilet.n.02",
    "tv":         "television.n.01",
    "laptop":     "laptop.n.01",
    "mouse":      "computer_mouse.n.01",
    "remote":     "remote_control.n.01",
    "keyboard":   "keyboard.n.01",
    "cell phone": "cellular_telephone.n.01",
    "microwave":  "microwave.n.02",
    "oven":       "oven.n.01",
    "toaster":    "toaster.n.02",
    "sink":       "sink.n.01",
    "refrigerator":"refrigerator.n.01",
    "book":       "book.n.01",
    "clock":      "clock.n.01",
    "vase":       "vase.n.01",
    "scissors":   "scissors.n.01",
    "teddy bear": "teddy.n.01",
    "hair drier": "hand_blower.n.01",
    "toothbrush": "toothbrush.n.01",
}

MAX_DEPTH = 3  # levels in the output tree (root = depth 0)

# Fallback root categories when no parent can be found in the label set.
# Ordered from most specific to most general — we pick the first label
# from the input that subsumes the orphan node according to WordNet.
FALLBACK_ROOT_SYNSETS = [
    "animal.n.01",
    "vehicle.n.01",
    "person.n.01",
    "building.n.01",
    "furniture.n.01",
    "food.n.01",
    "plant.n.02",  # plant organism (not factory)
    "electronic_equipment.n.01",
]


# ── Core functions ────────────────────────────────────────────────────────────

def _score_synset(synset, label_synsets: set) -> int:
    """
    Score a candidate synset by counting overlaps with the dataset label synsets
    across its immediate hypernyms, hyponyms, and part-meronyms.
    Higher = more connected to the rest of the label vocabulary.
    """
    neighbors = (
        set(synset.hypernyms())
        | set(synset.hyponyms())
        | set(synset.part_meronyms())
        | set(synset.part_holonyms())
    )
    return len(neighbors & label_synsets)


def get_synset(label: str, label_synsets: set = None):
    """
    Return best WordNet synset for a label string.

    Strategy (in order):
      1. Hard-coded override from SYNSET_OVERRIDES → always wins.
      2. Score all noun synsets by neighbourhood overlap with label_synsets.
         The synset whose immediate hypernyms / hyponyms / meronyms share
         the most entries with the rest of the dataset wins.
      3. Fall back to first noun synset if scoring is uninformative.

    Parameters
    ----------
    label        : raw label string (e.g. "car", "sports ball")
    label_synsets: set of already-resolved synsets for the full label list;
                   pass None on a first pass and re-score afterward if needed.
    """
    key = label.lower().strip()

    # 1. Hard override
    if key in SYNSET_OVERRIDES:
        try:
            return wn.synset(SYNSET_OVERRIDES[key])
        except Exception:
            pass  # override name invalid — fall through

    # 2. Collect all noun synsets
    candidates = wn.synsets(key.replace(" ", "_"), pos=wn.NOUN)
    if not candidates:
        return None

    if len(candidates) == 1 or not label_synsets:
        return candidates[0]

    # Score each candidate
    scored = [(c, _score_synset(c, label_synsets)) for c in candidates]
    best_syn, best_score = max(scored, key=lambda x: x[1])

    # If all scores are 0 fall back to first-sense heuristic
    if best_score == 0:
        return candidates[0]

    return best_syn


def is_abstract(synset) -> bool:
    return synset.name() in ABSTRACT_SYNSETS


def find_part_of_parent(synset, label_synsets: set):
    """
    Check if this synset is a PART OF any label synset via part_holonyms().
    Returns the matching label synset (the 'whole') or None.

    part_holonyms() answers: "what is X a part of?"
    Example: wheel.part_holonyms() → {car, bicycle, ...}
    """
    for holonym in synset.part_holonyms():
        if holonym in label_synsets:
            return holonym
        # One level up — sometimes WordNet uses a more specific holonym
        for hyp in holonym.hypernyms():
            if hyp in label_synsets:
                return hyp
    return None


def hypernym_path_filtered(synset, label_synsets: set):
    """
    Walk the hypernym chain upward from `synset`.

    Behaviour (improved over v1):
      1. If an exact label-synset ancestor is found → return it immediately.
      2. If no exact match exists → collect all non-abstract ancestors up to
         MAX_DEPTH+5 levels, then return the one with the shortest path
         distance to any label synset (nearest-neighbour in taxonomy).
      3. Stop ascending once we hit ABSTRACT_SYNSETS.
    """
    visited: set = set()
    # (synset_node, depth)
    queue = [(synset, 0)]
    non_abstract_ancestors: list[tuple] = []  # (node, depth)

    while queue:
        node, depth = queue.pop(0)
        if depth > MAX_DEPTH + 5:
            break
        for hyp in node.hypernyms():
            if hyp in visited or is_abstract(hyp):
                continue
            visited.add(hyp)
            # Exact dataset label match — return immediately
            if hyp in label_synsets:
                return hyp
            non_abstract_ancestors.append((hyp, depth + 1))
            queue.append((hyp, depth + 1))

    if not non_abstract_ancestors:
        return None

    # No exact match: find which non-abstract ancestor is closest to ANY label
    best_node = None
    best_dist = float("inf")

    for ancestor, _ in non_abstract_ancestors:
        for lsyn in label_synsets:
            dist = ancestor.shortest_path_distance(lsyn)
            if dist is not None and dist < best_dist:
                best_dist = dist
                best_node = ancestor

    return best_node  # may be None if WordNet distances are all None


def find_fallback_parent(synset, label_synset_map: dict):
    """
    Last-resort parent: find a label in FALLBACK_ROOT_SYNSETS that subsumes
    this synset (i.e. appears in its hypernym closure).

    Returns the matching label string or None.
    """
    hypernym_closure = set(synset.closure(lambda s: s.hypernyms()))
    for fallback_name in FALLBACK_ROOT_SYNSETS:
        try:
            fb_syn = wn.synset(fallback_name)
        except Exception:
            continue
        if fb_syn in hypernym_closure:
            # See if we have this synset as one of our input labels
            for label, lsyn in label_synset_map.items():
                if lsyn == fb_syn:
                    return label
    return None


def build_hierarchy(labels: list[str]) -> dict[str, list[str]]:
    """
    Build a clean parent→[children] hierarchy dict from a list of label strings.

    Edge priority:
      PART-OF (meronym) > HYPERNYM > FALLBACK

    Debug output is printed to stdout for every label.
    """
    print("\n── Synset Resolution ──────────────────────────────────────")

    # ── Step 1a: first pass — map labels → synsets (no scoring context yet)
    label_synset: dict[str, object] = {}
    for label in labels:
        s = get_synset(label)
        if s:
            label_synset[label] = s

    label_synsets_set = set(label_synset.values())

    # ── Step 1b: second pass — re-score with full label context
    for label in labels:
        s = get_synset(label, label_synsets_set)
        if s:
            label_synset[label] = s
            print(f"  {label!r:25s} → {s.name():35s} ({s.definition()[:60]})")
        else:
            print(f"  [WARN] No synset found for {label!r} — will be root.")

    # Refresh after second pass
    label_synsets_set = set(label_synset.values())

    synset_to_labels: dict = defaultdict(list)
    for label, syn in label_synset.items():
        synset_to_labels[syn].append(label)

    # ── Step 2: Find parent for each label
    print("\n── Parent Assignment ──────────────────────────────────────")
    child_to_parent: dict[str, str] = {}
    child_to_edge_type: dict[str, str] = {}

    for label, syn in label_synset.items():
        other_synsets = label_synsets_set - {syn}

        # Priority 1: PART-OF (meronym / holonym)
        parent_syn = find_part_of_parent(syn, other_synsets)
        edge_type = "PART-OF"

        # Priority 2: HYPERNYM
        if parent_syn is None:
            parent_syn = hypernym_path_filtered(syn, other_synsets)
            edge_type = "HYPERNYM"

        if parent_syn is not None:
            parent_labels = synset_to_labels.get(parent_syn, [])
            if parent_labels:
                child_to_parent[label] = parent_labels[0]
                child_to_edge_type[label] = edge_type
                print(f"  {label!r:20s} ──[{edge_type}]──▶ {parent_labels[0]!r}")
                continue

        # Priority 3: FALLBACK
        fallback = find_fallback_parent(syn, label_synset)
        if fallback and fallback != label:
            child_to_parent[label] = fallback
            child_to_edge_type[label] = "FALLBACK"
            print(f"  {label!r:20s} ──[FALLBACK]──▶ {fallback!r}")
        else:
            print(f"  {label!r:20s} ──[ROOT] no parent found")

    # ── Step 3: Cycle detection
    print("\n── Cycle Detection ────────────────────────────────────────")

    def has_cycle(child: str, parent: str) -> bool:
        visited = {child}
        cur = parent
        while cur in child_to_parent:
            if cur in visited:
                return True
            visited.add(cur)
            cur = child_to_parent[cur]
        return False

    safe_relations: dict[str, str] = {}
    for child, parent in child_to_parent.items():
        if child == parent:
            print(f"  [SELF-LOOP REMOVED] {child!r}")
            continue
        if not has_cycle(child, parent):
            safe_relations[child] = parent
        else:
            print(f"  [CYCLE REMOVED] {child!r} → {parent!r}")

    if not any(True for _ in safe_relations):  # nothing removed
        print("  ✓ No cycles detected.")

    # ── Step 4: Enforce MAX_DEPTH
    print("\n── Depth Pruning ──────────────────────────────────────────")
    _depth_memo: dict[str, int] = {}

    def depth_of(label: str) -> int:
        if label in _depth_memo:
            return _depth_memo[label]
        if label not in safe_relations:
            _depth_memo[label] = 0
            return 0
        d = 1 + depth_of(safe_relations[label])
        _depth_memo[label] = d
        return d

    pruned: dict[str, str] = {}
    any_pruned = False
    for child, parent in safe_relations.items():
        d = depth_of(child)
        if d <= MAX_DEPTH:
            pruned[child] = parent
        else:
            print(f"  [DEPTH PRUNED] {child!r} (depth={d} > {MAX_DEPTH})")
            any_pruned = True

    if not any_pruned:
        print("  ✓ All nodes within depth limit.")

    # ── Step 5: Build parent → [children] map
    hierarchy: dict[str, list[str]] = defaultdict(list)
    all_children = set(pruned.keys())
    all_labels = set(labels)

    for child, parent in pruned.items():
        hierarchy[parent].append(child)

    # Every label appears (roots appear as keys with empty lists)
    for label in all_labels:
        if label not in hierarchy and label not in all_children:
            hierarchy[label] = hierarchy.get(label, [])

    return dict(hierarchy)


def print_tree(hierarchy: dict[str, list[str]], indent: int = 0, node: str = None):
    """Pretty-print the hierarchy tree recursively."""
    if node is None:
        all_children = {c for children in hierarchy.values() for c in children}
        roots = [k for k in hierarchy if k not in all_children]
        for root in sorted(roots):
            print_tree(hierarchy, indent=0, node=root)
        return
    prefix = "  " * indent + ("└─ " if indent else "")
    print(f"{prefix}{node}")
    for child in sorted(hierarchy.get(node, [])):
        print_tree(hierarchy, indent + 1, child)


# ── Demo / CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Example: combined ADE20K + COCO labels
    EXAMPLE_LABELS = [
        # Coarse / living things
        "animal", "person",
        # Animals
        "dog", "cat", "bird", "horse", "cow", "sheep", "elephant",
        "bear", "zebra", "giraffe",
        # Person parts
        "head", "arm", "leg", "eye",
        # Vehicles (coarse)
        "vehicle",
        # Specific vehicles
        "car", "bus", "truck", "bicycle", "motorcycle", "airplane", "boat",
        # Vehicle parts
        "wheel", "door", "window",
        # Furniture / indoor
        "chair", "table", "couch", "bed",
        # Electronics
        "tv", "laptop", "cell phone",
        # Food
        "apple", "banana", "pizza", "cake",
        # Outdoor / scene
        "tree", "building", "road", "sky",
    ]

    print("=" * 60)
    print("WordNet Hierarchy Builder — Segmentation Labels  (v2)")
    print("=" * 60)
    print(f"\nInput: {len(EXAMPLE_LABELS)} labels")

    hierarchy = build_hierarchy(EXAMPLE_LABELS)

    print("\n── Tree View ──────────────────────────────────────────────")
    print_tree(hierarchy)

    print("\n── JSON Output ────────────────────────────────────────────")
    output = {k: v for k, v in hierarchy.items() if v}
    print(json.dumps(output, indent=2))

    # Save to file
    with open("hierarchy_output.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\n✓ Saved to hierarchy_output.json")