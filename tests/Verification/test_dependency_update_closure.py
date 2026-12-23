"""Regress the direct-consumer lock update path used by dependency updaters."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path("tools/Boutquin.Numerics.StressRunner/Boutquin.Numerics.StressRunner.csproj")
UNIT = Path("tests/Boutquin.Numerics.Tests.Unit/Boutquin.Numerics.Tests.Unit.csproj")
DOTNET = shutil.which("dotnet") or "dotnet"


def runner_framework():
    """The runner's single target framework, which keys its lock file."""
    frameworks = [node.text for node in ET.parse(ROOT / RUNNER).iter("TargetFramework")]
    assert len(frameworks) == 1, frameworks
    return frameworks[0]


def replay_version(cache, package, pinned):
    """A cached version of the package other than the pinned one.

    The replay only needs the central version to change. Which other version
    is cached depends on the machine, so take the nearest one that is there.
    """
    def key(version):
        return tuple(int(part) for part in version.split("."))

    cached = [path.name for path in (cache / package).glob("*")
              if (path / f"{package}.{path.name}.nupkg").exists()
              and path.name != pinned and path.name.replace(".", "").isdigit()]
    assert cached, (f"the replay needs a second version of {package} in {cache}; "
                    f"only the pinned {pinned} is cached")
    return max(cached, key=key)


def evaluation_inputs(project):
    """The files MSBuild reads to evaluate a project, besides the project file.

    These are the directory-level files in the project's folder and every
    folder above it, and the files the project imports by a relative path.
    """
    found = set()
    folders = [project.parent, *project.parent.parents]
    for folder in folders:
        for name in ["Directory.Build.props", "Directory.Build.targets", "Directory.Packages.props"]:
            if (ROOT / folder / name).exists():
                found.add(folder / name)
    for node in ET.parse(ROOT / project).iter("Import"):
        target = node.attrib["Project"]
        assert "$(" not in target, f"{project} imports {target}; resolve it here"
        found.add(Path(os.path.normpath(project.parent / target)))
    return found


def test_stress_runner_exposes_every_test_dependency_to_the_updater():
    roots = {node.attrib["Include"] for node in ET.parse(ROOT / UNIT).iter("PackageReference")}
    runner = {node.attrib["Include"]: node for node in ET.parse(ROOT / RUNNER).iter("PackageReference")}
    assert set(runner) == roots
    lock = json.loads((ROOT / RUNNER.parent / "packages.lock.json").read_text())
    framework = runner_framework()
    assert set(lock["dependencies"]) == {framework}
    for name, reference in runner.items():
        assert "Version" not in reference.attrib
        assert set(reference.attrib["ExcludeAssets"].split(";")) >= {"build", "buildTransitive"}
        assert lock["dependencies"][framework][name]["type"] == "Direct"


def test_test_package_update_refreshes_the_whole_locked_solution(tmp_path):
    # Restore needs only manifests, not the production/test source or binaries.
    # An already cached adjacent version keeps this replay independent of feeds.
    # The pinned version moves with dependency updates; replay against the
    # adjacent cached version so the test stays valid after each bump.
    package = "xunit.runner.visualstudio"
    pinned = next(node for node in ET.parse(ROOT / "Directory.Packages.props").iter("PackageVersion")
                  if node.attrib["Include"] == package)
    before = pinned.attrib["Version"]
    cache = Path.home() / ".nuget/packages"
    after = replay_version(cache, package, before)
    assert (cache / package / after / f"{package}.{after}.nupkg").exists()
    solution = ET.parse(ROOT / "Boutquin.Numerics.slnx")
    projects = [Path(node.attrib["Path"]) for node in solution.iter("Project")]
    manifests = {Path("Boutquin.Numerics.slnx"), Path("global.json"), Path("nuget.config")}
    for project in projects:
        manifests |= {project, project.parent / "packages.lock.json"} | evaluation_inputs(project)
    for path in sorted(manifests):
        (tmp_path / path.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, tmp_path / path)
    central_path = tmp_path / "Directory.Packages.props"
    central = ET.parse(central_path)
    version = next(node for node in central.iter("PackageVersion") if node.attrib["Include"] == package)
    assert version.attrib["Version"] == before
    version.attrib["Version"] = after
    central.write(central_path)

    def restore(path, mode):
        return subprocess.run([DOTNET, "restore", str(tmp_path / path), mode, "--disable-parallel", "-m:1",
                               "--source", str(cache), "-p:NuGetAudit=false", "-v", "q"],
                              capture_output=True, text=True, timeout=120)

    # Reproduce the retained defect: only the three original direct test
    # consumers are updated. The unchanged executable lock must fail closed.
    for project in projects:
        if project.parts[0] == "tests":
            result = restore(project, "--force-evaluate")
            assert result.returncode == 0, result.stdout + result.stderr
    stale = restore(Path("Boutquin.Numerics.slnx"), "--locked-mode")
    assert stale.returncode != 0 and "NU1004" in stale.stdout + stale.stderr
    assert "Boutquin.Numerics.StressRunner" in stale.stdout + stale.stderr

    # The executable is now a direct consumer too; the same update operation
    # includes its lock without changing the package versions a second time.
    updated = restore(RUNNER, "--force-evaluate")
    assert updated.returncode == 0, updated.stdout + updated.stderr
    current = restore(Path("Boutquin.Numerics.slnx"), "--locked-mode")
    assert current.returncode == 0, current.stdout + current.stderr
    lock = json.loads((tmp_path / RUNNER.parent / "packages.lock.json").read_text())
    assert lock["dependencies"][runner_framework()][package]["resolved"] == after
