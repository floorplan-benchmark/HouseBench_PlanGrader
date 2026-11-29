"""D3 room-level area requirements, relative area caps, and clear width references."""

VERSION = 'd3_room_rules/2.1-functional-envelope-gate'
GROUPS = {
    'living': ['living', 'livingroom', 'living_room', 'living room', 'lounge', 'family_room'],
    'dining': ['dining', 'diningroom', 'dining_room', 'dining room'],
    'kitchen': ['kitchen', 'cooking'],
    'bedroom': ['bedroom', 'masterroom', 'secondroom', 'guestroom', 'childroom', 'child room', 'master_room', 'master room',
                'second room', 'guest room', 'master bedroom'],
    'bathroom': ['bathroom', 'bath', 'toilet', 'wc', 'washroom'],
    'study': ['study', 'studyroom', 'study room', 'office'],
    'corridor': ['corridor', 'hallway', 'hall', 'foyer', 'entrance', 'entry'],
    'balcony': ['balcony', 'terrace'],
    'laundry': ['laundry'],
    'storage': ['storage', 'closet', 'walk-in', 'wall-in', 'utility', 'equipment'],
}
ALIASES = {x: {k} for k, values in GROUPS.items() for x in values}
ALIASES.update(
    ldk={'living', 'dining', 'kitchen'},
    living_dining={'living', 'dining'},
    livingdining={'living', 'dining'},
    living_dining_kitchen={'living', 'dining', 'kitchen'},
    livingdiningkitchen={'living', 'dining', 'kitchen'},
    living_kitchen={'living', 'kitchen'},
    other={'unknown'},
    unknown={'unknown'},
)

# Units are square meters (m^2) and meters (m).
AREA_M2 = dict(bedroom=5., study=5., living=10., kitchen=3.5, dining=3.5,
               bathroom=2.5, storage=2.5)
AREA_CAP = dict(kitchen='living', dining='living', bathroom='bedroom', balcony='living')
WIDTH_M = dict.fromkeys(GROUPS, 1.)
WIDTH_M.update(bedroom=1.8, kitchen=1.5)
IRREGULAR_WIDTH_M = 1.

LENGTH_TO_M = {'m': 1., 'cm': .01, 'mm': .001}


def functions(unit):
    out = set()
    for name in unit['functions']:
        key = str(name).strip().lower()
        out |= ALIASES.get(key, {'unknown'})
    return out or {'unknown'}


def area_requirement(groups, bathroom_rank=None, attributes=None):
    values = [v for name, v in AREA_M2.items() if name in groups]
    return sum(values) if values else None


def width_requirement(groups, entry_width_m=None):
    widths = [WIDTH_M.get(g, IRREGULAR_WIDTH_M) for g in groups]
    return (max(widths) if widths else IRREGULAR_WIDTH_M), 'fixed_function_width'


def rules_record():
    return dict(version=VERSION, area_m2=AREA_M2, relative_area_cap=AREA_CAP,
                rectangular_width_m=WIDTH_M, irregular_width_m=IRREGULAR_WIDTH_M,
                whole_room_envelope_width_m=WIDTH_M, envelope_method='minimum_area_rotated_rectangle',
                area_score='all_applicable_area_checks_pass', aggregation='equal_count_of_applicable_units',
                metric_names=['functional_area_pass_rate', 'clear_width_pass_rate'])
