"""Frozen residential room-function references; rooms are never filtered by window presence and mechanical exhaust is never inferred."""

VERSION = 'residential_function_reference/2.1-current-lighting-scope'
# Recognizable indoor functions; O1 inclusion is governed strictly by WINDOW_RATIO_SCOPE below.
LIGHT_FUNCTIONS = {'Bedroom', 'LivingRoom', 'Kitchen', 'StudyRoom', 'Bathroom', 'Toilet', 'DiningRoom',
                   'Laundry', 'Corridor', 'Hallway', 'Entrance', 'Staircase'}
# Reference window-to-floor area ratio (1/7) for bedrooms, living rooms, study rooms, and kitchens.
WINDOW_RATIO_SCOPE = {'Bedroom', 'LivingRoom', 'StudyRoom', 'Kitchen'}
WINDOW_RATIO = 1 / 7
VENTILATION_RATIOS = {name: .05 for name in
    ['Bedroom', 'LivingRoom', 'DiningRoom', 'StudyRoom', 'Bathroom', 'Toilet', 'Laundry']}
VENTILATION_RATIOS['Kitchen'] = .10


def reference_details(functions):
    """Distinguish direct code references from benchmark analogies so conventions are not presented as statutory text."""
    result = []
    for function in functions:
        light = ('GB55015-2021_3.1.18_window_floor_ratio_1_7' if function in {'Bedroom','LivingRoom','StudyRoom'}
                 else 'benchmark_kitchen_ratio_1_7_retained_from_historical_GB50096-2011_7.1.5;not_current_direct_clause'
                 if function=='Kitchen' else 'outside_frozen_window_ratio_scope')
        if function in {'Bedroom', 'LivingRoom', 'Kitchen'}:
            vent = 'GB55038-2025_6.3.3'
        elif function in {'Bathroom', 'Toilet'}:
            vent = 'GB50096-2011_7.2.4_daylit_bath_reference;applied_to_all_bathrooms_for_natural_potential_only'
        elif function in {'DiningRoom', 'StudyRoom'}:
            vent = 'GB50352-2019_7.2.4_living_working_space_reference'
        elif function == 'Laundry':
            vent = 'benchmark_laundry_natural_opening_reference_5_percent;not_explicit_room_specific_code_requirement'
        elif function in {'Corridor','Hallway','Entrance','Staircase'}:
            vent = 'circulation_or_support_space_not_independent_ventilation_target'
        else:
            vent = 'outside_independent_function_reference_scope'
        result.append(dict(function=function, daylight_reference=light, ventilation_reference=vent))
    return result
