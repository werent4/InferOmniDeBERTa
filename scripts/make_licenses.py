"""
THIRD_PARTY_LICENSES: the licenses of the code inside the wheels (ggml, cJSON, the Rust tokenizer, ...), a file of the
package by license-files in pyproject.toml.

    uv run --no-project --with nanobind python scripts/make_licenses.py

Needs cargo. Run it again after an update of a submodule, of thirdparty/tokenizers_c.Cargo.lock or of nanobind. The Rust
crates are those linked into the library, with the versions of the lock: not the ones that only run at build time.
"""
import glob
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request

import nanobind

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
THIRDPARTY = os.path.join(ROOT, "thirdparty")
OUTFILE = os.path.join(ROOT, "THIRD_PARTY_LICENSES")
TARGETS = ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-apple-darwin"]
# libgomp of manylinux_2_28 and the standard library of Rust: their texts are not on this machine
GCC = "https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-8.5.0/"
RUST = "https://raw.githubusercontent.com/rust-lang/rust/1.88.0/"
MICROSOFT = """\
Copyright (c) Microsoft Corporation. All rights reserved.

The Microsoft Visual C++ runtime and its OpenMP library, redistributed under the license terms of Microsoft Visual
Studio (https://visualstudio.microsoft.com/license-terms/) as files of its redistribution list
(https://learn.microsoft.com/visualstudio/releases/2022/redistribution)."""
RULE = "=" * 80


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as f:
        return f.read()


def download(url):
    with urllib.request.urlopen(url) as response:
        return response.read().decode("utf-8")


def between(text, start, end):
    # fails when an update moves the license
    return text[text.index(start) + len(start):text.index(end, text.index(start) + len(start))]


def uncomment(text):
    # the leading comment of a source file, // or /* */, without its marks
    lines = []
    for line in text.splitlines():
        if not re.match(r"\s*(//|/?\*)", line):
            break
        lines.append(re.sub(r"^\s*(//|/\*+|\*/|\*) ?", "", line))
    return "\n".join(lines)


def cargo(directory, *args):
    return subprocess.run(["cargo", *args], cwd=directory, check=True, stdout=subprocess.PIPE, text=True).stdout


def linked_crates():
    # (name, version) -> (license, directory), from a copy of the crate with our lock, as thirdparty/CMakeLists.txt
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "src"))
        rust = os.path.join(THIRDPARTY, "tokenizers-cpp", "rust")
        shutil.copy(os.path.join(rust, "Cargo.toml"), tmp)
        shutil.copy(os.path.join(rust, "src", "lib.rs"), os.path.join(tmp, "src"))
        shutil.copy(os.path.join(THIRDPARTY, "tokenizers_c.Cargo.lock"), os.path.join(tmp, "Cargo.lock"))
        packages = json.loads(cargo(tmp, "metadata", "--locked", "--format-version", "1"))["packages"]
        linked = set()
        for target in TARGETS:
            tree = cargo(tmp, "tree", "--locked", "--target", target, "--edges", "normal,no-proc-macro", "--prefix",
                         "none", "--format", "{p}")
            linked |= {tuple(line.split()[:2]) for line in tree.splitlines() if line}
    crates = {}
    for package in packages:
        # source: None for tokenizers_c itself, it is tokenizers-cpp
        if (package["name"], "v" + package["version"]) in linked and package["source"]:
            directory = os.path.dirname(package["manifest_path"])
            crates[package["name"], package["version"]] = (package["license"], directory)
    return crates


def crate_license(name, directory):
    # MIT where there is a choice, else Apache-2.0, else the only file
    files = sorted(path for path in glob.glob(os.path.join(directory, "*"))
                   if re.match(r"(licen[cs]e|copying)", os.path.basename(path), re.IGNORECASE))
    for kind in ("mit", "apache", ""):
        for path in files:
            if kind in os.path.basename(path).lower():
                return read(path)
    raise RuntimeError(f"{name}: no license file in {directory}")


ggml = read(THIRDPARTY, "ggml", "LICENSE")
yarn = re.search(r"// MIT licensed\. (Copyright .*)", read(THIRDPARTY, "ggml", "src", "ggml-cpu", "ops.cpp")).group(1)
robin_map = os.path.join(os.path.dirname(nanobind.__file__), "ext", "robin_map", "include", "tsl", "robin_map.h")
nanobind_license = next(f for f in importlib.metadata.files("nanobind") if f.name == "LICENSE")
crates = linked_crates()
oniguruma = os.path.join(next(d for (name, _), (_, d) in crates.items() if name == "onig_sys"), "oniguruma", "COPYING")

# (what, license, text)
sections = [
    ("ggml", "MIT", ggml),
    ("llamafile sgemm (in ggml)", "MIT",
     uncomment(read(THIRDPARTY, "ggml", "src", "ggml-cpu", "llamafile", "sgemm.cpp"))),
    ("YaRN (in ggml)", "MIT", re.sub(r"Copyright .*", lambda _: yarn, ggml, count=1)),
    ("cJSON", "MIT", read(THIRDPARTY, "cJSON", "LICENSE")),
    ("stb_image", "MIT", between(read(THIRDPARTY, "stb", "stb_image.h"), "ALTERNATIVE A - MIT License\n", "-----")),
    ("nanobind", "BSD-3-Clause", nanobind_license.read_text()),
    ("robin_map (in nanobind)", "MIT", uncomment(read(robin_map))),
    ("tokenizers-cpp", "Apache-2.0", read(THIRDPARTY, "tokenizers-cpp", "LICENSE")),
    ("Oniguruma (in onig_sys)", "BSD-2-Clause", read(oniguruma)),
    ("Rust standard library", "MIT OR Apache-2.0", download(RUST + "LICENSE-MIT")),
    ("libgomp (Linux wheels only: a file of its own in inferomnideberta.libs, renamed by auditwheel, from the gcc "
     "package of AlmaLinux 8;\nsources: https://repo.almalinux.org/vault/8/BaseOS/Source/Packages/)",
     "GPL-3.0-or-later WITH GCC-exception-3.1",
     download(GCC + "COPYING.RUNTIME") + "\n\n" + download(GCC + "COPYING3")),
    ("msvcp140.dll, vcomp140.dll (Windows wheels only: files of their own in inferomnideberta.libs, renamed by "
     "delvewheel)", "Microsoft Visual Studio redistributable files", MICROSOFT),
]
sections += [(f"{name} {version} (Rust crate)", license, crate_license(name, directory))
             for (name, version), (license, directory) in sorted(crates.items())]

# the same text once, under the names of all that have it
texts = {}
for what, license, text in sections:
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")
    texts.setdefault(" ".join(text.split()), (text, []))[1].append(f"{what}: {license}")

with open(OUTFILE, "w", encoding="utf-8", newline="\n") as f:
    f.write("The wheels of inferomnideberta contain the code of these projects, under their licenses.\n")
    for text, names in texts.values():
        f.write(f"\n{RULE}\n" + "\n".join(names) + f"\n{RULE}\n\n{text}\n")
print(f"{os.path.normpath(OUTFILE)}: {len(sections)} projects ({len(crates)} Rust crates), {len(texts)} texts")
