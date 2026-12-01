"""Frozen bounded scalar/dense ONE-STEP tests; never a manuscript PDE run."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,sys,traceback,importlib.metadata as md
HERE=Path(__file__).resolve().parent;STAGE=HERE.parents[1];FROZEN=STAGE/'solver_frozen_v1'
sys.path[:0]=[str(HERE),str(FROZEN),str(FROZEN/'base/legacy')]
import numpy as np
from decimal import Decimal,localcontext
from numba import njit
from floating_point import flush_subnormals
from worker_floating_point import worker_subnormals
from reaction_stable import reaction_stable
from adi_extension_transport import advance_control,TransportFailure
from extension_diagnostics import kinetic_argument,bits,artifact_report,require_nonnegative_boundary

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load_fixture():
    with np.load(HERE/'fixtures_small.npz') as z:return {k:z[k].copy() for k in z.files}
def args(q,state):
    return (*state,q['wx'],q['wy0'],q['wy1'],q['Dx'],q['Dy'],q['hx'],q['hy'],q['vx'],q['vy'],q['f'],
        float(q['delta']),float(q['inlet']),q['r'],q['B0'],q['Bh'],q['B1'])

def matrices(q):
    """Independent global dense FV assembly, never imported face helpers."""
    nx,ny=q['B0'].shape;n=nx*ny;Lx=np.zeros((n,n));Ly0=np.zeros((n,n));Ly1=np.zeros((n,n))
    sx0=np.zeros(n);sxunit=np.zeros(n);theta=q['r'][0]
    def k(i,j):return i*ny+j
    left_alpha=np.zeros(ny);left_beta=np.zeros(ny);right_alpha=np.zeros(ny);right_beta=np.zeros(ny)
    for j in range(ny):
        for face in range(nx+1):
            diffusion=theta*q['Dx'][face,j]/q['hx'][face]
            if face==0:diffusion*=q['f'][j]
            alpha=max(q['wx'][face,j],0.)+diffusion;beta=min(q['wx'][face,j],0.)-diffusion
            if face==0:
                Lx[k(0,j),k(0,j)]+=beta/q['vx'][0]
                sxunit[k(0,j)]+=alpha/q['vx'][0];left_alpha[j]=alpha;left_beta[j]=beta
            elif face==nx:
                Lx[k(nx-1,j),k(nx-1,j)]-=alpha/q['vx'][-1]
                sx0[k(nx-1,j)]-=beta*float(q['outlet'])/q['vx'][-1]
                right_alpha[j]=alpha;right_beta[j]=beta
            else:
                Lx[k(face-1,j),k(face-1,j)]-=alpha/q['vx'][face-1]
                Lx[k(face-1,j),k(face,j)]-=beta/q['vx'][face-1]
                Lx[k(face,j),k(face-1,j)]+=alpha/q['vx'][face]
                Lx[k(face,j),k(face,j)]+=beta/q['vx'][face]
    for field,Ly in ((q['wy0'],Ly0),(q['wy1'],Ly1)):
        for i in range(nx):
            for face in range(1,ny):
                diffusion=theta*q['Dy'][i,face]/q['hy'][face]
                alpha=max(field[i,face],0.)+diffusion;beta=min(field[i,face],0.)-diffusion
                Ly[k(i,face-1),k(i,face-1)]-=alpha/q['vy'][face-1]
                Ly[k(i,face-1),k(i,face)]-=beta/q['vy'][face-1]
                Ly[k(i,face),k(i,face-1)]+=alpha/q['vy'][face]
                Ly[k(i,face),k(i,face)]+=beta/q['vy'][face]
    return Lx,Ly0,Ly1,sx0,sxunit,left_alpha,left_beta,right_alpha,right_beta

def local_map(c,a,b,delta,r):
    out=np.zeros((8,*c.shape))
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            rawbits=bits(c[i,j]);negative=bool(rawbits>>63 and rawbits&0x7fffffffffffffff)
            effective=0. if negative else c[i,j]
            value=reaction_stable(effective,a[i,j],b[i,j],delta,r)
            if value[-1]!=0:raise AssertionError(('Dense reference scalar status',value[-1]))
            out[:,i,j]=value[:-1]
    return out

def dense_reference(q,target=None):
    c,a,b=q['state'];nx,ny=c.shape;d=float(q['delta']);r=q['r'];lc=r[10]
    Lx,Ly0,Ly1,sx0,sxu,ai,bi,ao,bo=matrices(q)
    first=local_map(c,a,b,d,r);T1=first[5]+first[6]
    AX=np.diag((q['Bh']*(1+d*lc)).ravel())-d*Lx
    rhs=(q['B0']*c-T1).ravel()+d*(Ly0@c.ravel()+sx0)
    zero=np.linalg.solve(AX,rhs);unit=np.linalg.solve(AX,d*sxu)
    J0=float(np.dot(q['vy'],bi*zero.reshape(nx,ny)[0]))
    J1=float(np.dot(q['vy'],ai+bi*unit.reshape(nx,ny)[0]))
    cb=float(q['inlet']) if target is None else (target-J0)/J1
    X=np.linalg.solve(AX,rhs+d*sxu*cb).reshape(nx,ny) if target is None else (zero+cb*unit).reshape(nx,ny)
    second=local_map(X,first[0],first[1],d,r);T2=second[5]+second[6]
    AY=np.diag((q['B1']*(1+d*lc)).ravel())-d*Ly1
    rhsY=(q['Bh']*X-T2).ravel()+d*(Lx@X.ravel()+sx0+sxu*cb)
    C=np.linalg.solve(AY,rhsY).reshape(nx,ny)
    states=np.stack((C,second[0],second[1]))
    vol=q['vx'][:,None]*q['vy'][None,:]
    left=ai*cb+bi*X[0];right=ao*X[-1]+bo*float(q['outlet'])
    incoming=2*d*q['vy']*left;outgoing=2*d*q['vy']*right
    net=float(np.sum(incoming-outgoing))
    gross=float(np.maximum(incoming,0.).sum()+np.maximum(-outgoing,0.).sum())
    M0=float(np.sum(vol*(q['B0']*c+a+b)))
    M1=float(np.sum(vol*(q['B1']*C+second[0]+second[1])))
    Ga=float(np.sum(vol*(first[2]+second[2])));Gp=float(np.sum(vol*(first[3]+second[3])))
    Gc=float(d*lc*np.sum(vol*(q['Bh']*X+q['B1']*C)))
    er=first[7]+second[7];E=float(np.sum(vol*er));R=M1-M0-net+Ga+Gp+Gc
    # Independent positive unit-response balance for the X implicit system.
    U=unit.reshape(nx,ny);down=float(np.dot(q['vy'],ao*U[-1]))
    response_balance=d*J1-float(np.sum(vol*q['Bh']*(1+d*lc)*U))-d*down
    pivots=np.zeros((2,nx,ny))
    for j in range(ny):
        ids=[i*ny+j for i in range(nx)];A=AX[np.ix_(ids,ids)];p=A[0,0];pivots[0,0,j]=p
        for i in range(1,nx):p=A[i,i]-A[i,i-1]*A[i-1,i]/p;pivots[0,i,j]=p
    for i in range(nx):
        ids=[i*ny+j for j in range(ny)];A=AY[np.ix_(ids,ids)];p=A[0,0];pivots[1,i,0]=p
        for j in range(1,ny):p=A[j,j]-A[j,j-1]*A[j-1,j]/p;pivots[1,i,j]=p
    return dict(state=states,X=X,cb=cb,J0=J0,J1=J1,pivots=pivots,
        physical_R=R,E=E,S=M0+gross,net_input=net,Ga=Ga,Gp=Gp,Gc=Gc,
        response_balance=response_balance,stage_maps=np.stack((first,second)))

def ensure_close(actual,expected,label):
    if not np.allclose(actual,expected,rtol=2e-13,atol=2e-17):
        raise AssertionError((label,float(np.max(np.abs(np.asarray(actual)-expected)))))

def matrix_case(q,output,name,target=None):
    state=q['state'].copy()
    reference=dense_reference(q,target)
    metrics,cb,extra=advance_control(*args(q,state),outlet_c=float(q['outlet']),target_inlet_rate=target)
    ensure_close(state,reference['state'],name+'/state')
    ensure_close(extra['raw_intermediate_c'],reference['X'],name+'/intermediate')
    ensure_close(extra['raw_intermediate_ca'],reference['stage_maps'][0,0],name+'/actual intermediate active')
    ensure_close(extra['raw_intermediate_cp'],reference['stage_maps'][0,1],name+'/actual intermediate passive')
    ensure_close(extra['thomas_pivots'],reference['pivots'],name+'/independent pivots')
    ensure_close(cb,reference['cb'],name+'/inlet')
    if target is not None:
        ensure_close(extra['affine_J0'],reference['J0'],name+'/J0');ensure_close(extra['affine_J1'],reference['J1'],name+'/J1')
        ensure_close(extra['inlet_net_rate'],target,name+'/applied flux')
    ensure_close(metrics[:,8].sum(),reference['Ga'],name+'/Ga');ensure_close(metrics[:,9].sum(),reference['Gp'],name+'/Gp')
    ensure_close(metrics[:,10].sum(),reference['Gc'],name+'/Gc')
    ensure_close(metrics[:,1].sum(),reference['net_input'],name+'/net boundary')
    if not np.all(extra['thomas_pivots']>0.):raise AssertionError('Nonpositive pivot')
    if abs(reference['physical_R'])/reference['S']>=1e-9:raise AssertionError('Independent physical mass failed')
    if abs(extra['raw_physical_mass_residual'])/reference['S']>=1e-9:raise AssertionError('Kernel physical mass failed')
    if abs(reference['physical_R']-reference['E'])>2048*np.finfo(float).eps*reference['S']:
        raise AssertionError('Reaction-discrepancy-adjusted residual exceeds linear/global roundoff')
    if abs(reference['response_balance'])>2048*np.finfo(float).eps*max(abs(reference['J1']),1e-30):
        raise AssertionError('Independent positive unit-response balance failed')
    if not all(extra['extension_artifacts']['artifact_gates'].values()):raise AssertionError('Artifact gate failed')
    np.savez_compressed(output/(name+'.npz'),state=state,metrics=metrics,X=extra['raw_intermediate_c'],
        aX=extra['raw_intermediate_ca'],bX=extra['raw_intermediate_cp'],
        er=extra['grouped_e_r'],pivots=extra['thomas_pivots'],completion=extra['parallel_completion'],
        dense_state=reference['state'],dense_X=reference['X'],dense_pivots=reference['pivots'])
    return {'name':name,'passed':True,'max_state_error':float(np.max(abs(state-reference['state']))),
        'physical_mass_over_S':abs(reference['physical_R'])/reference['S'],
        'R_minus_E':reference['physical_R']-reference['E'],'cb':cb,
        'gross_signed_net_distinction':bool(np.any(extra['stage_gross_boundary'][:,1:]>0.)),
        'source_scope':'Independent dense matrices; kinetic scalar separately independently verified',
        'artifacts':extra['extension_artifacts']}

def tiny_fixture(rawbits):
    q=load_fixture();one=np.array([[rawbits]],dtype=np.uint64).view(np.float64)
    q.update(state=np.stack((one,np.full((1,1),.0002),np.zeros((1,1)))),
        wx=np.zeros((2,1)),wy0=np.zeros((1,2)),wy1=np.zeros((1,2)),
        Dx=np.full((2,1),1e-5),Dy=np.zeros((1,2)),hx=np.full(2,.1),hy=np.full(2,.1),
        vx=np.ones(1),vy=np.ones(1),f=np.ones(1),B0=np.full((1,1),.3),Bh=np.full((1,1),.3),B1=np.full((1,1),.3),
        inlet=np.array(0.),outlet=np.array(0.),delta=np.array(.1))
    q['r'][11:13]=0.
    if int(q['state'].view(np.uint64)[0,0,0])!=rawbits:raise AssertionError('Tiny input bits lost before the test')
    return q

def wide_fixture():
    """5x20 additionally exercises TWO X blocks and every one of4 Y workers."""
    q=load_fixture();nx,ny=5,20
    q.update(state=np.stack((np.full((nx,ny),.0007),np.full((nx,ny),.0001),np.full((nx,ny),.001))),
        wx=np.zeros((nx+1,ny)),wy0=np.zeros((nx,ny+1)),wy1=np.zeros((nx,ny+1)),
        Dx=np.full((nx+1,ny),2e-5),Dy=np.full((nx,ny+1),1.5e-5),
        hx=np.linspace(.08,.16,nx+1),hy=np.linspace(.04,.07,ny+1),
        vx=np.array([.11,.13,.17,.19,.23]),vy=np.linspace(.1,.17,ny),f=np.linspace(.2,1.,ny),
        B0=np.full((nx,ny),.3),Bh=np.full((nx,ny),.3001),B1=np.full((nx,ny),.3002))
    return q

def main():
    a=argparse.ArgumentParser();a.add_argument('--output',required=True);arg=a.parse_args()
    out=Path(arg.output).resolve()
    if not out.is_relative_to(HERE/'results'):raise ValueError('Bounded test output outside declared directory')
    if out.exists():raise FileExistsError(out)
    manifest=json.loads((HERE/'extension_source_manifest.json').read_text())
    for name,digest in manifest['sources'].items():
        if sha(HERE/name)!=digest:raise ValueError('Frozen prototype source differs: '+name)
    if os.environ.get('NUMBA_NUM_THREADS')!='4' or os.environ.get('OPENBLAS_NUM_THREADS')!='2':raise ValueError('Declared4/BLAS2 required')
    out.mkdir(parents=True);checks=[]
    try:
        with worker_subnormals(),flush_subnormals():
            for control in ('baseline','A0','kd'):
                q=load_fixture()
                if control=='A0':q['r'][11:13]=0.
                if control=='kd':q['r'][13]=1/54000.
                checks.append(matrix_case(q,out,'prescribed_'+control))
            q=load_fixture();ref=dense_reference(q)
            for cb in (0.,float(q['r'][1]),2.5*float(q['r'][1])):
                checks.append(matrix_case(q,out,'matched_'+str(cb).replace('.','p'),ref['J0']+cb*ref['J1']))
            # Washout remains a prescribed clean-water source; gross/signed
            # contributions are checked on the same actual X intermediate.
            q=load_fixture();q['inlet']=np.array(0.)
            checks.append(matrix_case(q,out,'prescribed_washout'))
            checks.append(matrix_case(wide_fixture(),out,'two_blocks_all_four_workers'))
            for name,u in [('negative_normal',bits(-1e-303)),('negative_subnormal',0x8000000000000001),('signed_zero',0x8000000000000000)]:
                q=tiny_fixture(u);state=q['state'].copy()
                met,cb,extra=advance_control(*args(q,state),outlet_c=0.)
                report=extra['extension_artifacts'];count=report['raw_states']['input_c0']['negative_count']
                if count!=(0 if name=='signed_zero' else 1):raise AssertionError('Lost raw IEEE negative classification')
                if name!='signed_zero':
                    if Decimal(report['unweighted_input_exposure_decimal'])<=0:raise AssertionError('Flushed negative exposure hidden')
                    if extra['extension_involved_event_support'][0,3]!=1:raise AssertionError('Event did not use effective zero')
                if name=='negative_normal':
                    if Decimal(report['negative_aqueous_degradation_decimal'])<=0:raise AssertionError('Negative Gc underflow masked')
                    if Decimal(report['boundary_negativepart_artifact']['ghost_total_input_decimal'])<=0:raise AssertionError('Boundary ghost underflow masked')
                if not all(report['artifact_gates'].values()):raise AssertionError('Tiny artifact cap failed')
                checks.append({'name':name,'passed':True,'artifacts':report,
                    'raw_initial_bits':f'{u:016x}','final_raw_bits':f'{bits(state[0,0,0]):016x}'})
            for field,value in [('c',-1.5e-12),('a',-1e-30),('b',.009)]:
                q=load_fixture();p={'c':0,'a':1,'b':2}[field];q['state'][p,0,0]=value
                try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']))
                except ValueError:checks.append({'name':'invalid_'+field,'passed':True})
                else:raise AssertionError('Invalid raw or retained-stock state admitted')
            for field in (1,2):
                q=load_fixture();q['state'].view(np.uint64)[field,0,0]=np.uint64(0x8000000000000001)
                try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']))
                except ValueError:checks.append({'name':'invalid_negative_subnormal_phase_'+str(field),'passed':True})
                else:raise AssertionError('Stored negative-subnormal phase admitted')
            for value,label in ((np.nan,'nan'),(np.inf,'inf')):
                q=load_fixture();q['state'][0,0,0]=value
                try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']))
                except ValueError:checks.append({'name':'nonfinite_'+label+'_rejected','passed':True})
                else:raise AssertionError('Nonfinite raw state admitted')
            for name in ('inlet','outlet'):
                q=load_fixture();q[name]=np.array(np.uint64(0x8000000000000001)).view(np.float64)
                try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']))
                except ValueError:checks.append({'name':'stored_negative_subnormal_'+name+'_rejected_under_FTZ','passed':True})
                else:raise AssertionError('Stored negative-subnormal prescribed boundary admitted')
            witness=np.array([0x8000000000000001],dtype=np.uint64).view(np.float64)
            try:require_nonnegative_boundary(witness[0])
            except ValueError:checks.append({'name':'same_matched_reconstructed_BC_guard_rejects_stored_subnormal_under_FTZ',
                'passed':True,'scope':'Direct shared serial reconstructed-BC guard; not a claim division produced this witness'})
            else:raise AssertionError('Matched reconstructed boundary guard admitted stored negative subnormal')
            q=load_fixture();q['r'][0]=0.
            try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']))
            except ValueError:checks.append({'name':'zero_porosity_rejected_before_compiled_scan','passed':True})
            else:raise AssertionError('Zero physical porosity admitted')
            q=load_fixture();q['r']=q['r'][:-1].copy()
            try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']))
            except ValueError:checks.append({'name':'parameter_shape_rejected_before_compiled_scan','passed':True})
            else:raise AssertionError('Wrong parameter shape admitted')
            q=tiny_fixture(bits(-1e-303));zero=np.zeros((1,1))
            diagnostic=artifact_report(q['state'][0],zero,zero,q['B0'],q['Bh'],q['B1'],q['vx'],q['vy'],
                float(q['delta']),q['r'],np.zeros((2,1,1)),np.zeros((2,26)),0.,0.)
            if all(diagnostic['artifact_gates'].values()):raise AssertionError('Nonzero artifact passed with S=0')
            checks.append({'name':'nonzero_artifact_at_zero_S_rejected','passed':True,'scope':'Direct diagnostic algebra fixture only'})
            @njit(cache=False)
            def explicit_failure(c,a,b,d,r):return a,b,0.,0.,0,0.,0.,0.,2
            @njit(cache=False)
            def unexpected_raise(c,a,b,d,r):
                if c>=0.:raise ValueError('Intentional one-step source test callback failure')
                return a,b,0.,0.,0,0.,0.,0.,0
            for matched in (False,True):
                for fn,label,code in ((explicit_failure,'status',2),(unexpected_raise,'throw',3)):
                    q=wide_fixture();state=q['state'].copy()
                    try:advance_control(*args(q,state),reaction_kernel=fn,outlet_c=float(q['outlet']),
                        target_inlet_rate=ref['J0']+.004*ref['J1'] if matched else None)
                    except TransportFailure as exc:
                        if exc.observation[0,0]!=code:raise AssertionError(('Wrong completion/status rejection',exc.observation))
                        checks.append({'name':('matched_' if matched else 'fixed_')+label+'_reject','passed':True,
                            'partial_state_disclosed':exc.partial_state})
                    else:raise AssertionError('Failed callback work accepted')
            q=load_fixture();bad=ref['J0']-.001*ref['J1']
            try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']),target_inlet_rate=bad)
            except TransportFailure:checks.append({'name':'infeasible_negative_inlet_rejected','passed':True})
            else:raise AssertionError('Negative matched inlet accepted')
        result={'passed':True,'scope':'Bounded synthetic ONE-STEP/TWO-SWEEP tests only; no manuscript Model/Pressure/trajectory',
            'method_PDE_execution_authorized':False,'method_selected':False,'checks':checks,
            'manifest_sha256':sha(HERE/'extension_source_manifest.json'),'fixture_sha256':sha(HERE/'fixtures_small.npz'),
            'shared_scalar_sha256':sha(HERE/'reaction_stable.py'),
            'runtime':{'executable':sys.executable,'numba_threads':4,'blas_threads':2,'packages':{n:md.version(n) for n in ('numpy','scipy','numba','llvmlite')}},
            'data_hashes':{p.name:sha(p) for p in out.glob('*.npz')}}
        for name,digest in manifest['sources'].items():
            if sha(HERE/name)!=digest:raise ValueError('Prototype source changed during test')
        write(out/'extension_test_receipt.json',result);print(json.dumps({'passed':True,'checks':len(checks),'output':str(out)}),flush=True)
    except Exception as exc:
        write(out/'failure_receipt.json',{'passed':False,'exception':repr(exc),'traceback':traceback.format_exc(),
            'completed_checks':checks,'manifest_sha256':sha(HERE/'extension_source_manifest.json')})
        raise

if __name__=='__main__':main()
