"""Fresh same-method BVI and12-control definitions; no model construction."""
REFERENCE_CASES=('B','V','I')
CONTROL_CASES=('VM','VMI','S','SM','A0','P','E1','E2','U','UP','F1','F2')
PHYSICAL_KEYS=('L','H','storage','porosity','inlet_width','c_inlet','p_ambient','p_inlet',
    'permeability_x','permeability_y','viscosity','D_x','D_y','D0','omega_D',
    'capacity_a','capacity_p','transition_a','transition_p','beta_ar','beta_aa',
    'beta_ad','beta_p0','lambda_c','lambda_a','lambda_p')

def validate_cases(phase,names):
    allowed=REFERENCE_CASES if phase=='reference' else CONTROL_CASES if phase=='controls' else ()
    if not names or len(names)!=len(set(names)) or any(n not in allowed for n in names):raise ValueError('Invalid phase/case selection')
    return tuple(names)

def source_value(name,time,c0,last_cb=0.,side='right',switch=18000.):
    if name in ('VM','VMI','SM','F1','F2'):return last_cb
    if name in ('E1','E2'):
        import numpy as np
        return c0*(-np.expm1(-(.001 if name=='E1' else .0005)*time))
    if name in ('U','UP') and (time>switch+1e-8 or (abs(time-switch)<1e-8 and side!='left')):return 0.
    return c0

def definition(name):
    if name not in REFERENCE_CASES+CONTROL_CASES:raise ValueError(name)
    return {'case':name,'hydraulic_mode':'steady' if name in ('S','SM') else 'transient',
        'dispersion':'variable_scalar' if name in ('V','VM','VMI') else 'constant_isotropic_prespecified_Dref' if name=='I' else 'constant_anisotropic',
        'adsorbed_decay':name!='A0','passive_desorption':name in ('P','UP'),
        'source_kind':'matched_stage_signed_net' if name in ('VM','VMI','SM') else 'equal_final_shaped_signed_net' if name in ('F1','F2')
            else 'exponential_concentration' if name in ('E1','E2') else 'clean_water_switch' if name in ('U','UP') else 'constant_concentration',
        'matched_new_reference':'I' if name=='VMI' else 'B' if name in ('VM','SM','F1','F2') else None,
        'historical_forcing_allowed':False,'fresh_full_pressure_horizon_s':54000.,'shared_clock':'candidate160',
        'passive_desorption_is_not_degradation':True,'prespecified_Dref_m2_s':3.0702707615283295e-5}

def compatible_metadata(name,Fnorm,switch=18000.):
    """Original reader fields, recording the actual computed normalization."""
    if name not in REFERENCE_CASES+CONTROL_CASES:raise ValueError(name)
    return dict(hydraulic_mode='steady' if name in ('S','SM') else 'transient',
        dispersion='variable_scalar' if name in ('V','VM','VMI') else 'constant_isotropic' if name=='I' else 'constant_anisotropic',
        source={'kind':'matched_stage_net' if name in ('VM','VMI','SM') else
            'equal_final_shaped_net' if name in ('F1','F2') else 'exponential_concentration' if name in ('E1','E2') else
            'clean_water_washout' if name in ('U','UP') else 'constant_concentration',
            'matched_reference':'I' if name=='VMI' else 'B' if name in ('VM','SM','F1','F2') else None,
            'phi_s_inv':.001 if name in ('E1','F1') else .0005 if name in ('E2','F2') else None,
            'shaped_flux_normalization':Fnorm.get(name),'switch_time_s':switch if name in ('U','UP') else None})
