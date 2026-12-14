"""Build the private ctypes library with the same Fortran sources as fpm."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class FortranBuild(build_ext):
    def build_extension(self, ext):
        root = Path(__file__).resolve().parent
        library = Path(self.get_ext_fullpath(ext.name)).resolve()
        library.parent.mkdir(parents=True, exist_ok=True)
        Path(self.build_temp).mkdir(parents=True, exist_ok=True)
        compiler = os.environ.get("FC", "gfortran")
        flags = shlex.split(os.environ.get("FFLAGS", ""))
        if not Path(compiler).name.startswith(("ifx", "ifort")):
            flags.append("-frecursive")
        else:
            flags.append("-recursive")
        flags.append("-fPIC")
        # Isolate this build from existing compiler profiles and fpm test binaries.
        with TemporaryDirectory(dir=self.build_temp) as directory:
            work = Path(directory).resolve()
            shutil.copytree(root / "src", work / "src")
            shutil.copyfile(root / "fpm.toml", work / "fpm.toml")
            subprocess.run(["fpm", "build", "--profile", "release", "--compiler", compiler,
                            "--flag=" + " ".join(flags)], cwd=work, check=True)
            modules, = (work / "build").rglob("sheath_model.mod")
            archive, = (work / "build").rglob("libsheath-model.a")
            shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            sources = [str(root / source) for source in ext.sources]
            subprocess.run([compiler, *flags, "-O3", shared, "-I" + str(modules.parent),
                            *sources, str(archive), "-o", str(library)], cwd=work, check=True)


bindings = sorted(Path("bindings").glob("*.f90"), key=lambda p: (p.name != "steady.f90", p.name))
setup(ext_modules=[Extension("sheath_model._models", sources=[p.as_posix() for p in bindings])],
      cmdclass={"build_ext": FortranBuild})
