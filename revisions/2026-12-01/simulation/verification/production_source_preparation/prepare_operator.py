"""Copy approved physical kernels and assemble a gated fast-diagnostic API."""
from pathlib import Path
import ast,difflib
HERE=Path(__file__).resolve().parent;STAGE=HERE.parents[1]
PROTO=STAGE/'verification/adi_extension_prototype_v1';DEST=STAGE/'solver_adi_kinetic_extension_v1'
source=(PROTO/'adi_extension_transport.py').read_text(encoding='utf-8')
prefix=source[:source.index('\nclass TransportFailure')]
prefix=prefix.replace('from base import storage_transport as _base','from .base import storage_transport as _base')
prefix=prefix.replace('from base.storage_transport import','from .base.storage_transport import')
prefix=prefix.replace('from reaction_stable import reaction_stable','from .reaction_stable import reaction_stable')
start=prefix.index('from extension_diagnostics import');end=prefix.index('\n\n',start)
prefix=prefix[:start]+'''from .guard_support import (kinetic_argument,negative_nonzero,verify_domain,require_nonnegative_boundary,
    require_status_and_completion,require_affine_completion,finish_checked)
from .fast_artifacts import step_bounds,exact,Interval,record_tree
from .execution_gate import require_call
'''+prefix[end:]
api=(HERE/'production_api_template.txt').read_text(encoding='utf-8')
result=prefix+'\n\n'+api
ast.parse(result)
target=DEST/'transport_control.py'
if target.exists():raise FileExistsError(target)
target.write_text(result,encoding='utf-8')
(DEST/'approved_prototype_to_production.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),result.splitlines(True),
    fromfile='approved/adi_extension_transport.py',tofile='production/transport_control.py')),encoding='utf-8')
print('Prepared operator source only; no kernels imported or executed')
