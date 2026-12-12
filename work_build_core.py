import concurrent.futures,hashlib,json,urllib.request,os
from pathlib import Path
ROOT=Path('/root/projects/rsfusion-benchmark/.mechanism_deps')
commit='2ed52ead062a51a64521ed3871d52914bf532876'
relroot='kernels/selective_scan/csrc/selective_scan'
files=['cub_extra.cuh','reverse_scan.cuh','selective_scan.h','selective_scan_common.h','static_switch.h','uninitialized_copy.cuh','cus/selective_scan.cpp','cus/selective_scan_bwd_kernel.cuh','cus/selective_scan_core_bwd.cu','cus/selective_scan_core_fwd.cu','cus/selective_scan_fwd_kernel.cuh']
def get(rel):
    url=f'https://raw.githubusercontent.com/MzeroMiko/VMamba/{commit}/{relroot}/{rel}'
    path=ROOT/'sources/vmamba_core'/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    data=urllib.request.urlopen(url,timeout=30).read();path.write_bytes(data)
    return rel,dict(url=url,sha256=hashlib.sha256(data).hexdigest())
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool: records=dict(pool.map(get,files))
(ROOT/'sources/vmamba_core/source_identity.json').write_text(json.dumps(dict(repo='MzeroMiko/VMamba',commit=commit,files=records),indent=2))
print('SOURCE_DOWNLOADED',len(records),flush=True)
import sys
sys.path.insert(0,str(ROOT/'build_tools'))
os.environ['PATH']=str(ROOT/'build_tools/bin')+os.pathsep+os.environ['PATH']
os.environ['PYTHONPATH']=str(ROOT/'build_tools')
from torch.utils.cpp_extension import load
out=ROOT/'site-packages';out.mkdir(parents=True,exist_ok=True)
os.environ['MAX_JOBS']='1';os.environ['TORCH_CUDA_ARCH_LIST']='9.0+PTX'
base=ROOT/'sources/vmamba_core'
module=load(name='selective_scan_cuda_core',sources=[str(base/'cus'/p) for p in ['selective_scan.cpp','selective_scan_core_fwd.cu','selective_scan_core_bwd.cu']],
    extra_include_paths=[str(base)],extra_cflags=['-O2','-std=c++17'],
    extra_cuda_cflags=['-O2','-std=c++17','--use_fast_math','--expt-relaxed-constexpr','--expt-extended-lambda','-U__CUDA_NO_HALF_OPERATORS__','-U__CUDA_NO_HALF_CONVERSIONS__','-U__CUDA_NO_BFLOAT16_OPERATORS__','-U__CUDA_NO_BFLOAT16_CONVERSIONS__','-U__CUDA_NO_BFLOAT162_OPERATORS__','-U__CUDA_NO_BFLOAT162_CONVERSIONS__'],
    build_directory=str(out),verbose=True)
print('IMPORT_SUCCESS',module.__file__,flush=True)