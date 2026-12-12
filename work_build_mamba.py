import concurrent.futures,hashlib,json,urllib.request,os,sys
from pathlib import Path
ROOT=Path('/root/projects/rsfusion-benchmark/.mechanism_deps')
commit=json.load(urllib.request.urlopen('https://api.github.com/repos/state-spaces/mamba/commits/v2.3.2.post1',timeout=20))['sha']
files=['csrc/selective_scan/'+p for p in ['reverse_scan.cuh','selective_scan.cpp','selective_scan.h','selective_scan_bwd_bf16_complex.cu','selective_scan_bwd_bf16_real.cu','selective_scan_bwd_fp16_complex.cu','selective_scan_bwd_fp16_real.cu','selective_scan_bwd_fp32_complex.cu','selective_scan_bwd_fp32_real.cu','selective_scan_bwd_kernel.cuh','selective_scan_common.h','selective_scan_fwd_bf16.cu','selective_scan_fwd_fp16.cu','selective_scan_fwd_fp32.cu','selective_scan_fwd_kernel.cuh','static_switch.h','uninitialized_copy.cuh']]+['mamba_ssm/ops/selective_scan_interface.py','mamba_ssm/utils/torch.py']
def get(rel):
    url=f'https://raw.githubusercontent.com/state-spaces/mamba/{commit}/{rel}'
    path=ROOT/'sources/mamba'/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    data=urllib.request.urlopen(url,timeout=30).read();path.write_bytes(data)
    return rel,dict(url=url,sha256=hashlib.sha256(data).hexdigest())
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool: records=dict(pool.map(get,files))
(ROOT/'sources/mamba/source_identity.json').write_text(json.dumps(dict(repo='state-spaces/mamba',version='2.3.2.post1',commit=commit,files=records),indent=2))
print('SOURCE_DOWNLOADED',len(records),flush=True)
sys.path.insert(0,str(ROOT/'build_tools'))
os.environ['PATH']=str(ROOT/'build_tools/bin')+os.pathsep+os.environ['PATH'];os.environ['PYTHONPATH']=str(ROOT/'build_tools')
os.environ['MAX_JOBS']='1';os.environ['TORCH_CUDA_ARCH_LIST']='9.0+PTX'
from torch.utils.cpp_extension import load
out=ROOT/'build_mamba_ptx';out.mkdir(parents=True,exist_ok=True)
base=ROOT/'sources/mamba/csrc/selective_scan'
sources=[str(base/'selective_scan.cpp')]+[str(x) for x in sorted(base.glob('*.cu'))]
module=load(name='selective_scan_cuda',sources=sources,extra_include_paths=[str(base)],extra_cflags=['-O2','-std=c++17'],
 extra_cuda_cflags=['-gencode=arch=compute_90,code=compute_90','-O2','-std=c++17','--use_fast_math','--expt-relaxed-constexpr','--expt-extended-lambda','-U__CUDA_NO_HALF_OPERATORS__','-U__CUDA_NO_HALF_CONVERSIONS__','-U__CUDA_NO_BFLOAT16_OPERATORS__','-U__CUDA_NO_BFLOAT16_CONVERSIONS__','-U__CUDA_NO_BFLOAT162_OPERATORS__','-U__CUDA_NO_BFLOAT162_CONVERSIONS__'],build_directory=str(out),verbose=True)
import shutil
shutil.copy2(module.__file__,ROOT/'site-packages'/Path(module.__file__).name)
print('IMPORT_SUCCESS',module.__file__,flush=True)