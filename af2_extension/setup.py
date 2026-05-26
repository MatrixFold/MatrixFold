from skbuild import setup
import torch, sysconfig, pybind11, os, shutil

# ---------- 依赖路径 ----------
kml_path = '/opt/HPCKit/latest/kml/gcc'
kmpi_path = '/opt/HPCKit/latest/hmpi/gcc/hmpi'

kml_include_path  = os.path.join(kml_path,  'include')
kml_lib_path      = os.path.join(kml_path,  'lib')
kblas_lib_path    = os.path.join(kml_path,  'lib/kblas/omp')
kmpi_include_path = os.path.join(kmpi_path, 'include')
kmpi_lib_path     = os.path.join(kmpi_path, 'lib')

# ---------- Torch & pybind11 ----------
libtorch_python_path = os.path.join(torch.__path__[0], "lib", "libtorch_python.so")
if not os.path.exists(libtorch_python_path):
    raise RuntimeError(f"Cannot find libtorch_python.so at: {libtorch_python_path}")

cmake_args = [
    f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path};{pybind11.get_cmake_dir()}",
    f"-DCMAKE_INCLUDE_PATH={sysconfig.get_paths()['include']}",
    f"-DTORCH_PYTHON_LIB={libtorch_python_path}",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    f"-DKMPI_LIBRARY_DIRS={kmpi_lib_path}",
    f"-DKBLAS_LIBRARY_DIRS={kblas_lib_path}",
    f"-DKML_LIBRARY_DIRS={kml_lib_path}",
    f"-DKMPI_INCLUDE_DIRS={kmpi_include_path}",
    f"-DKML_INCLUDE_DIRS={kml_include_path}",
    "-GNinja",
    "-DCMAKE_BUILD_TYPE=Debug",
]

# ---------- 可选启用 ccache ----------
if shutil.which("ccache"):
    cmake_args += [
        "-DCMAKE_C_COMPILER_LAUNCHER=ccache",
        "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
    ]
else:
    print("[setup.py] NOTICE: ccache not found — building without compiler cache.")

setup(
    name='kblas_op',
    version='0.1',
    description='KBLAS OP with CMake',
    author='Your Name',
    license='MIT',
    packages=[],
    cmake_install_dir=f".",  # will install kblas_op.so in current directory
    cmake_args= cmake_args
)