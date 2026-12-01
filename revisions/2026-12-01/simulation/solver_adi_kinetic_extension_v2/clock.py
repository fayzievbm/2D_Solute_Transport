"""Shared predeclared160s clock; algebra only, no Model/Pressure import."""
import math
import numpy as np
FIXED_TIMES=(0.,1800.,3600.,7200.,18000.,18360.,21600.,36000.,54000.)
PROFILE={'name':'candidate160','initial_startup_s':800.,'restart_start_s':18000.,
    'restart_duration_s':160.,'restart_first_argument_scale':.25,'source_jump_smoothed':False}

def startup_steps(dt,end=800.,initial=1e-4):
    growth=1+dt/end
    n=math.ceil(math.log1p(end*(growth-1)/initial)/math.log(growth))
    first=end*(growth-1)/math.expm1(n*math.log(growth))
    steps=first*np.exp(np.arange(n)*math.log(growth));steps*=end/float(steps.sum())
    assert dt/steps[-1]<=growth*(1+1e-6)
    return steps,growth

def make_schedule(dt,duration,switch):
    if dt<=0 or duration<=0 or switch<=0:raise ValueError('Positive clock inputs required')
    startup,_=startup_steps(dt,initial=1e-4*(dt/4))
    restart,_=startup_steps(dt,end=160.,initial=.25*1e-4*(dt/4))
    events=sorted(set(v for v in (*FIXED_TIMES,duration,switch) if 0<=v<=duration))
    t=0.;count=0;local_count=0;epoch=0.;ramp_end=800.;index=1;starts=[];steps=[]
    while t<duration-1e-8:
        if abs(t-switch)<1e-7 and epoch!=switch:
            t=switch;epoch=switch;ramp_end=160.;local_count=0
        family=restart if epoch else startup
        step=float(family[local_count]) if local_count<len(family) and t-epoch<ramp_end-1e-7 else dt
        step=min(step,duration-t)
        if t<epoch+ramp_end-1e-7:step=min(step,epoch+ramp_end-t)
        if index<len(events):step=min(step,events[index]-t)
        if step<=0:raise ValueError('Invalid event clock')
        starts.append(t);steps.append(step)
        t+=step;count+=1;local_count+=1
        if abs(t-epoch-ramp_end)<1e-7:t=epoch+ramp_end
        if index<len(events) and abs(t-events[index])<1e-7:index+=1
    return np.asarray(starts),np.asarray(steps),events
