"""Fixed canonical room function vocabulary; functions are mapped strictly from declared room labels."""

GROUPS = {
    'living': ['living', 'livingroom', 'living_room', 'living room', 'lounge', 'family_room'],
    'dining': ['dining', 'diningroom', 'dining_room', 'dining room'],
    'kitchen': ['kitchen', 'cooking'],
    'bedroom': ['bedroom', 'masterroom', 'secondroom', 'guestroom', 'childroom', 'child room', 'master_room', 'master room', 'second room', 'guest room', 'master bedroom'],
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
LIVING = {'living', 'dining', 'kitchen'}
PUBLIC = {'living', 'dining'}
VERSION = 'd3_functions/1.1'


def classify(units):
    result = {}
    for u in units:
        mapped = set()
        for name in u['functions']:
            key = str(name).strip().lower()
            mapped.update(ALIASES.get(key, {'unknown'}))
        result[u['id']] = mapped or {'unknown'}
    return result


def transition(unit, functions):
    return bool('corridor' in functions and unit.get('attributes', {}).get('access') != 'private')
