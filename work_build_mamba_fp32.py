import hashlib,json,os,sys
from pathlib import Path
ROOT=Path('/root/projects/rsfusion-benchmark/.mechanism_deps')
base=ROOT/'sources/mamba/csrc/selective_scan'
out=ROOT/'build_mamba_fp32';out.mkdir(exist_ok=True)
cpp=(base/'selective_scan.cpp').read_text()
for macro,arg,alias in [('DISPATCH_ITYPE_FLOAT_AND_HALF_AND_BF16','ITYPE','input_t'),('DISPATCH_WTYPE_FLOAT_AND_HALF_AND_BF16','WTYPE','weight_t'),('DISPATCH_WTYPE_FLOAT_AND_COMPLEX','WTYPE','weight_t')]:
    start=cpp.index('#define '+macro);end=cpp.index('\n\n',start)
    replacement=f'#define {macro}({arg}, NAME, ...) '+'\\\n'+f' TORCH_CHECK({arg} == at::ScalarType::Float, "FP32-only mechanism scan build rejects other dtype"); '+'\\\n'+f' using {alias} = float; '+'\\\n'+' __VA_ARGS__();'
    cpp=cpp[:start]+replacement+cpp[end:]
(out/'selective_scan_fp32_binding.cpp').write_text(cpp)
fwd=(base/'selective_scan_fwd_fp32.cu').read_text()
fwd='\n'.join(line for line in fwd.splitlines() if 'complex_t' not in line)+'\n'
(out/'selective_scan_fwd_fp32_real.cu').write_text(fwd)
records={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'selective_scan_fp32_binding.cpp',out/'selective_scan_fwd_fp32_real.cu']}
(out/'build_specialization.json').write_text(json.dumps(dict(scope='FP32 real-only binding and explicit template instantiation; original CUDA math header and backward translation unit unchanged',generated_sha256=records),indent=2))
sys.path.insert(0,str(ROOT/'build_tools'));os.environ['PATH']=str(ROOT/'build_tools/bin')+os.pathsep+os.environ['PATH'];os.environ['PYTHONPATH']=str(ROOT/'build_tools');os.environ['MAX_JOBS']='1'
import torch.utils.cpp_extension as ext
ext._get_cuda_arch_flags=lambda *args,**kwargs: ['-gencode=arch=compute_90,code=compute_90']
module=ext.load(name='selective_scan_cuda',sources=[str(out/'selective_scan_fp32_binding.cpp'),str(out/'selective_scan_fwd_fp32_real.cu'),str(base/'selective_scan_bwd_fp32_real.cu')],extra_include_paths=[str(base)],extra_cflags=['-O2','-std=c++17'],extra_cuda_cflags=['-O2','-std=c++17','--use_fast_math','--expt-relaxed-constexpr','--expt-extended-lambda','-U__CUDA_NO_HALF_OPERATORS__','-U__CUDA_NO_HALF_CONVERSIONS__','-U__CUDA_NO_BFLOAT16_OPERATORS__','-U__CUDA_NO_BFLOAT16_CONVERSIONS__','-U__CUDA_NO_BFLOAT162_OPERATORS__','-U__CUDA_NO_BFLOAT162_CONVERSIONS__'],build_directory=str(out),verbose=True)
import shutil
shutil.copy2(module.__file__,ROOT/'site-packages'/Path(module.__file__).name)
print('IMPORT_SUCCESS',module.__file__,flush=True)