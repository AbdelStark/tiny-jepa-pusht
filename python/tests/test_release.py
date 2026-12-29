import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from checks import package, release
from checks.archives import checksums, pack
from jepa_pusht.errors import StageError
from jepa_pusht.provenance import LOCKS, read_json, ref, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[2]


def _workflow(name):
    source = (ROOT / ".github/workflows" / (name + ".yml")).read_text()
    return yaml.load(source, Loader=yaml.BaseLoader)


@pytest.mark.parametrize(("file", "job"), [("release", "source"), ("pages", "stage")])
def test_shell_rejects_bad_tags_before_staging(file, job):
    steps = _workflow(file)["jobs"][job]["steps"]
    guard = next(step["run"] for step in steps if "run" in step)
    env = dict(
        TRUSTED="true",
        PROTECTED="true",
        MODE="deploy",
        GITHUB_REPOSITORY="AbdelStark/tiny-jepa-pusht",
        GITHUB_REF_TYPE="tag",
        GITHUB_REF_NAME="v1.0.0",
    )
    # Isolate the source predicate from the branch and history of the checkout running this test.
    command = 'git() { test "$*" = "merge-base --is-ancestor HEAD origin/main"; }\n' + guard

    def accepts(**changes):
        values = {**env, **changes}
        values.setdefault("TAG_NAME", values["GITHUB_REF_NAME"])
        result = subprocess.run(["/bin/bash", "-ec", command], env=values, check=False)
        return result.returncode == 0

    assert accepts()
    if file == "release":
        assert not accepts(TAG_NAME="v1.0.1")
        assert not accepts(TRUSTED="false")
    assert not accepts(PROTECTED="false")
    assert not accepts(GITHUB_REF_TYPE="branch")
    for tag in ("v0.2.0", "v1.2.03", "v1.0.0-rc", "v1.0.0+build", "v1.0.0/"):
        assert not accepts(GITHUB_REF_NAME=tag), tag


def test_publication_requires_a_successful_review_and_separate_write_job():
    def workflow(name):
        doc = _workflow(name)
        assert doc["permissions"] == {"contents": "read"}
        for job in doc["jobs"].values():
            for step in job["steps"]:
                if "uses" in step:
                    assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"])
                if step.get("uses", "").startswith("actions/checkout@"):
                    assert step["with"]["persist-credentials"] == "false"
        return doc

    ci = workflow("ci")
    assert all("permissions" not in job for job in ci["jobs"].values())
    scorecard = ci["jobs"]["scorecard"]
    assert scorecard["if"] == "github.event_name == 'push'"
    assert scorecard["steps"][0]["with"]["publish_results"] == "false"
    build = workflow("release")
    assert build["on"]["workflow_dispatch"]["inputs"]["publish"]["default"] == "false"
    jobs = build["jobs"]
    assert "permissions" not in jobs["source"] and "permissions" not in jobs["verify"]
    assert jobs["verify"]["needs"] == "source"
    source_ref = jobs["source"]["steps"][0]["with"]["ref"]
    assert source_ref == "refs/tags/${{ env.TAG_NAME }}"
    assert jobs["verify"]["steps"][0]["with"]["ref"] == "${{ needs.source.outputs.commit }}"
    node = next(
        step
        for step in jobs["verify"]["steps"]
        if step.get("uses", "").startswith("actions/setup-node@")
    )
    assert node["with"]["package-manager-cache"] == "false" and "cache" not in node["with"]
    publish = jobs["publish"]
    assert publish["needs"] == "verify" and publish["environment"] == "release-publication"
    assert publish["permissions"] == {"contents": "write"}
    assert (
        publish["if"]
        == "github.event_name == 'workflow_dispatch' && inputs.publish && needs.verify.outputs.protected == 'true'"
    )
    site = workflow("pages")
    assert set(site["on"]) == {"workflow_dispatch"}
    assert "permissions" not in site["jobs"]["stage"]
    deploy = site["jobs"]["deploy"]
    assert deploy["needs"] == "stage"
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}


@pytest.mark.parametrize("value", ["1.01.0", "1.0.00", "1.2.3-rc1", "1.2.3+local", "2.0.0"])
def test_only_canonical_v1_tags(value):
    with pytest.raises(StageError, match="E_GATE"):
        release.tag("refs/tags/v" + value, value, protected=True, trusted=True)
    release.tag("refs/tags/v1.10.11", "1.10.11", protected=True, trusted=True)


@pytest.mark.parametrize(
    "name,protected,trusted",
    [
        ("refs/tags/v1.0.1", True, True),
        ("refs/tags/v1.0.0", False, True),
        ("refs/tags/v1.0.0", True, False),
        ("refs/heads/v1.0.0", True, True),
    ],
)
def test_wrong_release_source(name, protected, trusted):
    with pytest.raises(StageError):
        release.tag(name, "1.0.0", protected=protected, trusted=trusted)
    release.tag("refs/tags/v1.0.0", "1.0.0", protected=True, trusted=True)


def test_no_claim_for_review_build(tmp_path):
    for name in ("web", "docs", "rust"):
        (tmp_path / name).mkdir()
    with pytest.raises(SystemExit, match=r"scientific gate.*asset review.*approved timing"):
        release.prerequisites(tmp_path)


def test_withdrawal_has_no_assets(tmp_path):
    dest = tmp_path / "site"
    release.site(tmp_path, None, dest)
    assert [p.name for p in dest.iterdir()] == ["index.html"]
    assert b"withdrawn" in (dest / "index.html").read_bytes()
    with pytest.raises(StageError):
        release.site(tmp_path, None, dest)


def test_verified_download_and_whole_site_rollback(tmp_path, monkeypatch):
    folder = tmp_path / "prior"
    folder.mkdir()
    commit = "a" * 40
    web = {n: (ROOT / "web" / n).read_bytes() for n in package.WEB}
    for name in package.LICENSES:
        web[name] = (ROOT / name).read_bytes()
    pack(folder / package.SITE, web)
    for name in (
        release.NOTES,
        package.WHEEL,
        package.CRATE,
        package.SOURCE,
        package.DOCS,
        package.native_name(),
    ):
        (folder / name).write_bytes(b"synthetic")
    artifacts = [ref(p, p.name) for p in sorted(folder.iterdir())]
    root = tmp_path / "source"
    shutil.copytree(ROOT / "web", root / "web")
    for name in package.LICENSES:
        shutil.copyfile(ROOT / name, root / name)
    timings = ["docs/timings/1/model-" + runtime + ".json" for runtime in ("native", "wasm")]
    for name in (*LOCKS, release.GRAPH, release.GATE, release.INVENTORY, *timings):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(web["model.jepa"] if name == release.GRAPH else b"fixture")
    monkeypatch.setattr(release.docs, "versions", lambda _: package.VERSION)
    write_json(
        folder / release.MANIFEST,
        dict(
            schema=1,
            kind="release",
            version=package.VERSION,
            target=package.target(),
            commit=commit,
            locks=[ref(root / name, name) for name in LOCKS],
            policy=ref(root / release.GATE, release.GATE),
            model=ref(root / release.GRAPH, release.GRAPH),
            module=ref(root / release.MODULE, release.MODULE),
            timings=[ref(root / name, name) for name in timings],
            notices=ref(root / release.INVENTORY, release.INVENTORY),
            artifacts=artifacts,
            previous=None,
        ),
    )
    checksum = folder / release.CHECKSUMS
    checksum.write_bytes(checksums(folder, [p.name for p in folder.iterdir()]))
    outer = sha256_file(checksum)
    monkeypatch.setattr(release, "git_state", lambda _: (commit, False))
    monkeypatch.setattr(release, "cleared", lambda _: True)
    validate = release.validate_bundle

    def demo(directory, *, root, release):
        assert release
        return validate(directory)

    monkeypatch.setattr(release, "validate_bundle", demo)
    restored = tmp_path / "restored"
    release.site(root, folder, restored, outer)
    (root / timings[0]).write_bytes(b"stale")
    with pytest.raises(StageError):
        release.site(root, folder, tmp_path / "stale", outer)
    assert not (tmp_path / "stale").exists()
    entry = read_json(folder / release.MANIFEST)
    for key in ("locks", "timings", "notices", "policy", "model", "module"):
        with pytest.raises(StageError):
            release.source_refs({**entry, key: []})
    assert {p.name: p.read_bytes() for p in restored.iterdir()} == web
    for digest, revision in ((outer, "f" * 40), ("0" * 64, commit)):
        with pytest.raises(StageError):
            release.verify_download(folder, package.VERSION, revision, digest)
    wrong = tmp_path / "download"
    shutil.copytree(folder, wrong)
    (wrong / package.CRATE).write_bytes(b"changed")
    with pytest.raises(StageError):
        release.verify_download(wrong, package.VERSION, commit, outer)
    (folder / "unknown").write_bytes(b"rogue")
    with pytest.raises(StageError):
        release.verify_download(folder, package.VERSION, commit, outer)


def test_seal_requires_an_annotated_tag_for_this_commit(tmp_path):
    steps = _workflow("release")["jobs"]["source"]["steps"]
    guard = next(step["run"] for step in steps if step.get("id") == "seal")

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.name", "Release test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "tag.gpgsign", "false")
    git("commit", "--allow-empty", "-m", "release")
    digest = "f1" * 32
    git("tag", "light")
    git("tag", "-a", "missing", "-m", "no digest")
    git("tag", "-a", "trailing", "-m", f"SHA256SUMS {digest} extra")
    git("tag", "-a", "v1.0.0", "-m", f"SHA256SUMS {digest}")
    receipt = tmp_path / "outputs"

    def accepts(tag):
        result = subprocess.run(
            ["/bin/bash", "-ec", guard],
            cwd=tmp_path,
            env={"TAG_NAME": tag, "GITHUB_OUTPUT": str(receipt)},
            check=False,
        )
        return result.returncode == 0

    for tag in ("light", "missing", "trailing"):
        assert not accepts(tag)
    assert accepts("v1.0.0")
    git("commit", "--allow-empty", "-m", "next")
    assert not accepts("v1.0.0")
    output = dict(line.split("=", 1) for line in receipt.read_text().splitlines())
    assert output["digest"] == digest and output["protected"] == "true"
    for field, rev in (("commit", "HEAD^"), ("object", "v1.0.0")):
        actual = subprocess.check_output(["git", "rev-parse", rev], cwd=tmp_path, text=True)
        assert output[field] == actual.strip()


def test_recovery_requires_main_signed_tag_and_all_exact_protections():
    steps = _workflow("release")["jobs"]["source"]["steps"]
    guard = next(step["run"] for step in steps if "run" in step)
    mocks = r"""
git() {
    case "$*" in
        "rev-parse refs/tags/v1.0.0^{tag}") echo object ;;
        "merge-base --is-ancestor HEAD origin/main") return 0 ;;
        *) return 1 ;;
    esac
}
gh() {
    case "$*" in
        *git/tags/object*) echo "$SIGNED" ;;
        *rulesets/1*) echo "$RULESET" ;;
        *rulesets*) echo 1 ;;
        *) return 1 ;;
    esac
}
"""
    ruleset = (
        '{"target":"tag","enforcement":"active","conditions":{"ref_name":'
        '{"include":["refs/tags/v1.0.0"],"exclude":[]}},"rules":'
        '[{"type":"creation"},{"type":"update"},{"type":"deletion"}]}'
    )
    env = dict(
        SIGNED="true",
        RULESET=ruleset,
        TRUSTED="true",
        TAG_NAME="v1.0.0",
        GITHUB_REF_TYPE="branch",
        GITHUB_EVENT_NAME="workflow_dispatch",
        GITHUB_REF="refs/heads/main",
    )

    def accepts(**changes):
        return (
            subprocess.run(
                ["/bin/bash", "-ec", mocks + guard],
                env={**env, **changes},
                check=False,
            ).returncode
            == 0
        )

    assert accepts()
    assert not accepts(SIGNED="false")
    assert not accepts(GITHUB_EVENT_NAME="push")
    assert not accepts(GITHUB_REF="refs/heads/topic")
    for term in ("v1.0.0", "creation", "deletion", "update", "active"):
        assert not accepts(RULESET=ruleset.replace(term, "different"))
