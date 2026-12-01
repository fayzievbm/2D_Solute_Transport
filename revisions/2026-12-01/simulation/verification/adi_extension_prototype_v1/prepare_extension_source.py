"""Derive the explicitly NEW one-step ADI prototype, without numerical imports."""
from pathlib import Path
import ast,difflib,sys
HERE=Path(__file__).resolve().parent
STAGE=HERE.parents[1]
FROZEN=STAGE/'solver_frozen_v1'
def change(text,old,new,count=1):
    if text.count(old)!=count:raise AssertionError((old[:110],text.count(old),count))
    return text.replace(old,new)
original=(FROZEN/'transport_control.py').read_text()
doc_end=original.index('"""',3)+3
text='''"""NEW ADI kinetic-extension and stable-transfer one-step prototype.

The original delta(Xmid+Ystart), delta(Xmid+Yend) spatial operators are
retained. Kinetics uses an explicitly declared effective nonnegative input,
the dissolved transfer uses new branch integrals, and raw aqueous states,
fluxes and implicit signed mobile loss remain unchanged by diagnostics.
No exact raw aqueous positivity or old-result certification is claimed.
"""'''+original[doc_end:original.index('\ndef advance_control(')]
text=change(text,'from base.storage_transport import METRIC_NAMES,_xcoef,_ycoef,_record_cell,_finish',
    '''from base.storage_transport import METRIC_NAMES,_xcoef,_ycoef,_record_cell,_finish
from reaction_stable import reaction_stable
from extension_diagnostics import (kinetic_argument,negative_nonzero,verify_domain,require_nonnegative_boundary,
    require_status_and_completion,require_affine_completion,finish_checked,
    artifact_report,full_step_hydraulic_report,boundary_negative_artifact,mass_reconciliation_report)''')
for name in ('_fixed_stages','_matched_stages'):
    start=text.index('def '+name+'(');end=text.index('\n\n',start);signature=text[start:end]
    text=change(text,signature,change(signature,'reaction,start_time,outlet):',
        'reaction,start_time,outlet,info,capture,completion,erfield,pivots):'))
    start=text.index('def '+name+'(')
    end=text.index('\n@njit',start) if name=='_fixed_stages' else len(text)
    body=text[start:end]
    body=change(body,'    nblocks=(ny+15)//16',
        '    nblocks=(ny+15)//16\n    status_first=np.zeros((nblocks,3))\n    status_second=np.zeros((nx,3))\n    done_first=np.zeros(nblocks,np.uint8)\n    done_second=np.zeros(nx,np.uint8)'+ ('\n    done_applied=np.zeros(nblocks,np.uint8)' if name=='_matched_stages' else ''))
    body=change(body,'    events1=np.zeros((nx,8))',
        '    events1=np.zeros((nx,8))\n    extended_events0=np.zeros_like(events0)\n    extended_events1=np.zeros_like(events1)')
    body=change(body,'        for i in range(nx):\n            for j in range(j0,j1):',
        '        for i in range(nx):\n            if status_first[block,0]!=0:break\n            for j in range(j0,j1):')
    old='''                an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
                _observe(events0[block],co,ao,bo,an,bn,r,vx[i]*vy[j],delta)'''
    new='''                ce=kinetic_argument(co)
                an,bn,da,dp,nclip,Ta,Tp,er,status=reaction(ce,ao,bo,delta,r)
                if status!=0:
                    status_first[block,0]=status;status_first[block,1]=i;status_first[block,2]=j
                    break
                erfield[0,i,j]=er
                _observe(events0[block],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                if negative_nonzero(co):_observe(extended_events0[block],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)'''
    body=change(body,old,new)
    last_forward='                cs[i,j]=rhs/diag' if name=='_fixed_stages' else '                unit[i,j]=response/diag'
    body=change(body,last_forward+'\n        for i in range(nx-1,-1,-1):\n            for j in range(j0,j1):',
        last_forward+'\n        if status_first[block,0]!=0:continue\n        for i in range(nx-1,-1,-1):\n            for j in range(j0,j1):')
    marker='                _record_cell(row,i,j,cs[i,j],a[i,j],b[i,j],B0,Bh,wx,wy0,vx,vy,delta,lc)'
    firstcheck='\n        done_first[block]=1\n    require_status_and_completion(status_first,done_first,0,cs,a,b,1,start_time,delta,info,capture,completion)'
    if name=='_fixed_stages':body=change(body,marker,marker+firstcheck)
    else:
        marker0='                    unit[i,j]-=up[i,j]*unit[i+1,j]'
        body=change(body,marker0,marker0+firstcheck)
        body=change(body,marker,marker+'\n        done_applied[block]=1\n    require_affine_completion(done_applied,1,cs,a,b,1,start_time,delta,info,capture,completion)')
        body=change(body,"    if not np.isfinite(inlet) or inlet < 0.:\n        raise ValueError('Target inlet flux is infeasible for nonnegative concentration')",
            '    require_nonnegative_boundary(inlet)')
    body=change(body,'    _finish(metrics[0],lines0,-1.,cs,wx,Dx,hx,vx,vy,fractions,\n            inlet,outlet,theta,delta,start_time+delta)',
        '    finish_checked(metrics[0],lines0,-1.,cs,wx,Dx,hx,vx,vy,fractions,\n            inlet,outlet,theta,delta,start_time+delta,cs,a,b,r,1,start_time,info,capture)')
    body=change(body,'    intermediate=metrics[0,0]',
        '    aX,bX=a.copy(),b.copy()\n    intermediate=metrics[0,0]')
    old='''            an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
            _observe(events1[i],co,ao,bo,an,bn,r,vx[i]*vy[j],delta)'''
    new='''            ce=kinetic_argument(co)
            an,bn,da,dp,nclip,Ta,Tp,er,status=reaction(ce,ao,bo,delta,r)
            if status!=0:
                status_second[i,0]=status;status_second[i,1]=i;status_second[i,2]=j
                break
            erfield[1,i,j]=er
            _observe(events1[i],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            if negative_nonzero(co):_observe(extended_events1[i],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)'''
    body=change(body,old,new)
    body=change(body,'\n                transfer=an-ao+bn-bo+da+dp','\n                transfer=Ta+Tp')
    body=change(body,'\n            transfer=an-ao+bn-bo+da+dp','\n            transfer=Ta+Tp')
    body=change(body,'        for j in range(ny-1,-1,-1):',
        '        if status_second[i,0]!=0:continue\n        for j in range(ny-1,-1,-1):')
    marker='            _record_cell(row,i,j,c[i,j],a[i,j],b[i,j],Bh,B1,wx,wy1,vx,vy,delta,lc)'
    body=change(body,marker,marker+'\n        done_second[i]=1\n    require_status_and_completion(status_second,done_second,2,c,a,b,2,start_time,delta,info,capture,completion)')
    body=change(body,'    _finish(metrics[1],lines1,intermediate,cs,wx,Dx,hx,vx,vy,fractions,\n            inlet,outlet,theta,delta,start_time+delta)',
        '    finish_checked(metrics[1],lines1,intermediate,cs,wx,Dx,hx,vx,vy,fractions,\n            inlet,outlet,theta,delta,start_time+delta,c,a,b,r,2,start_time,info,capture)')
    # Check and record every actual Thomas pivot before division. Failure is
    # explicit status outside prange, never a callback exception or a repair.
    body=change(body,'\n                up[i,j]=uu/diag',
        '\n                if not np.isfinite(diag) or diag<=0.:\n                    status_first[block,0]=10;status_first[block,1]=i;status_first[block,2]=j\n                    break\n                pivots[0,i,j]=diag\n                up[i,j]=uu/diag')
    body=change(body,'\n            up[i,j]=uu/diag',
        '\n            if not np.isfinite(diag) or diag<=0.:\n                status_second[i,0]=10;status_second[i,1]=i;status_second[i,2]=j\n                break\n            pivots[1,i,j]=diag\n            up[i,j]=uu/diag')
    if name=='_fixed_stages':
        body=change(body,'return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1)',
            'return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1),cs,_sum_events(extended_events0,extended_events1),aX,bX')
    else:
        body=change(body,'return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1),inlet,J0,J1',
            'return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1),inlet,J0,J1,cs,_sum_events(extended_events0,extended_events1),aX,bX')
    text=text[:start]+body+text[end:]

api=(HERE/'extension_api_template.txt').read_text()
text=text+'\n\n'+api
ast.parse(text)
target=HERE/'adi_extension_transport.py'
if '--check' in sys.argv:
    if target.read_text(encoding='utf-8')!=text:raise ValueError('Generated operator no longer matches derivation/template')
    print('Exact generated source reconstruction passed; no numerical import')
    raise SystemExit(0)
if target.exists():raise FileExistsError(target)
target.write_text(text,encoding='utf-8')
(HERE/'adi_extension_transport.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile='frozen/transport_control.py',tofile='prototype/adi_extension_transport.py')),encoding='utf-8')
print('Prepared NEW ADI source only; no numerical import or execution')
