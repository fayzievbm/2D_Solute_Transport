"""Exact-rational frozen cap/floor refinement checks, from audited certificates.

No positive-part state, denominator epsilon, native tiny-product zero, or
decreasing upper envelope is substituted for the predeclared proof rule.
"""
from fractions import Fraction as F

CAP=F(1,10**11)
FLOOR=4096*F(1,2**52)
MEASURES=('max_negative_mobile_inventory','direct_kinetic_input_perturbation',
    'negative_aqueous_degradation','Bweighted_mean_input_exposure','boundary_ghost_input')

def endpoints(record):
    e=record['exact_fraction']
    lo=F(int(e['lower'][0]),int(e['lower'][1]));hi=F(int(e['upper'][0]),int(e['upper'][1]))
    assert 0<=lo<=hi
    return lo,hi

def compare_certificates(coarse_case,fine_case):
    a=coarse_case['numerical_diagnostics']['certified_normalized_artifact_intervals']
    b=fine_case['numerical_diagnostics']['certified_normalized_artifact_intervals']
    assert set(a)==set(b)==set(MEASURES)
    rows={}
    for name in MEASURES:
        alo,ahi=endpoints(a[name]);blo,bhi=endpoints(b[name])
        capped=ahi<=CAP and bhi<=CAP
        floor=ahi<=FLOOR and bhi<=FLOOR
        separated=bhi<alo
        passed=capped and (floor or separated)
        rows[name]={'passed':bool(passed),'coarse_interval':a[name],'fine_interval':b[name],
            'both_certified_upper_bounds_below_or_equal_cap':bool(capped),
            'both_certified_upper_bounds_below_or_equal_significance_floor':bool(floor),
            'fine_upper_strictly_less_than_coarse_lower':bool(separated),
            'basis':'Below fixed significance floor; no artificial monotonicity required' if floor
                else 'Separated intervals prove a strict decrease' if separated
                else 'Decreasing actual artifact not established by the archived intervals'}
    return {'passed':all(v['passed'] for v in rows.values()),'measures':rows,
        'normalized_cap_exact_fraction':[str(CAP.numerator),str(CAP.denominator)],
        'normalized_significance_floor_exact_fraction':[str(FLOOR.numerator),str(FLOOR.denominator)],
        'decreasing_upper_envelopes_alone_accepted':False,
        'whole_solution_error_bound_claimed':False}

def compare_case_sets(coarse,fine,names):
    rows={name:compare_certificates(coarse.runmap[name].audit['cases'][name],fine.runmap[name].audit['cases'][name])
        for name in names}
    return {'passed':all(v['passed'] for v in rows.values()),'cases':rows}
