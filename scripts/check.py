"""Run Broomstick's local and CI checks with Python 3 and the Rust toolchain."""

from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def cargo(*args, cwd=ROOT):
    print("+ cargo", *args, flush=True)
    subprocess.run(["cargo", *args], cwd=cwd, check=True)


class RustExamples(HTMLParser):
    """Read the code a user can copy, stripping rustdoc's syntax highlighting."""

    def __init__(self):
        super().__init__()
        self.lines = None
        self.examples = []

    def handle_starttag(self, tag, attrs):
        if tag == "pre" and "rust-example-rendered" in dict(attrs).get("class", "").split():
            self.lines = []

    def handle_data(self, data):
        if self.lines is not None:
            self.lines.append(data)

    def handle_endtag(self, tag):
        if tag == "pre" and self.lines is not None:
            self.examples.append("".join(self.lines))
            self.lines = None


def rendered_examples(module):
    parser = RustExamples()
    for page in sorted(module.rglob("*.html")):
        parser.feed(page.read_text(encoding="utf-8"))
    parser.close()

    if not parser.examples:
        raise RuntimeError(f"No rendered Rust examples found for {module.name}")

    # An item may be re-exported at several paths within a module.
    snippets = dict.fromkeys(parser.examples)
    return "\n".join(f"```rust\n{code}\n```\n" for code in snippets)


def check_consumer(project, features, examples, rustdoc):
    """Compile rendered guides, item examples and programs with only the facade."""
    (project / "src").mkdir()
    (project / "examples").mkdir()
    manifest = [
        "[package]",
        'name = "broomstick-consumer"',
        'version = "0.0.0"',
        'edition = "2024"',
        "publish = false",
        "[dependencies.broomstick]",
        f"path = {json.dumps(str(ROOT))}",
        "default-features = false",
        "[features]",
    ]
    # Component crates select their own imports under cfg(doc) or cfg(doctest).
    # Inlined items use facade imports from the compiled dependency metadata.
    guides = []

    for feature in features:
        manifest.append(f'{feature} = ["broomstick/std", "broomstick/{feature}"]')
        filename = f"{feature}.md"
        snippets = rendered_examples(rustdoc / feature)
        (project / "src" / filename).write_text(snippets, encoding="utf-8")
        guides.append(f'#![cfg_attr(feature = "{feature}", doc = include_str!("{filename}"))]')

    (project / "Cargo.toml").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (project / "src/lib.rs").write_text("\n".join(guides) + "\n", encoding="utf-8")

    for feature in features:
        cargo("test", "--doc", "--features", feature, cwd=project)

    for target in examples:
        name = target["name"]
        required_list = [f for f in target["required-features"] if f != "std"]
        required = ",".join(required_list)
        shutil.copyfile(target["src_path"], project / "examples" / f"{name}.rs")
        cargo("run", "--example", name, "--features", required, cwd=project)


def main():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT
    ))
    packages = {p["name"]: p for p in metadata["packages"]}
    facade = packages.pop("broomstick")
    features = facade["features"]["full"]
    examples = [t for t in facade["targets"] if "example" in t["kind"]]

    os.environ["CARGO_TARGET_DIR"] = metadata["target_directory"]
    os.environ["RUSTDOCFLAGS"] = os.environ.get("RUSTDOCFLAGS", "") + " -D warnings"

    cargo("fmt", "--all", "--check")
    cargo(
        "clippy", "--workspace", "--all-targets", "--all-features",
        "--", "-D", "warnings", "-D", "clippy::missing_errors_doc",
    )
    cargo("test", "--workspace")
    cargo("test", "--workspace", "--all-features")
    cargo("test", "--workspace", "--release", "--all-features")
    cargo("test", "--test", "ulp_audit", "--no-default-features", "--features", "core")

    # Verify no_std, alloc, and minimal feature builds on component crates.
    no_std_lib_checks = [
        ("broomstick-roots", []),
        ("broomstick-views", []),
        ("broomstick-views", ["--features", "serde"]),
        ("broomstick-differentiation", []),
        ("broomstick-differentiation", ["--features", "serde"]),
        (
            "broomstick",
            [
                "--features",
                "core,sum,complex,roots,simd,stats,views,differentiation,interval,serde",
            ],
        ),
        ("broomstick", ["--features", "alloc,full,serde"]),
        ("broomstick", ["--features", "alloc,full,exact,serde"]),
    ]
    for crate, extra in no_std_lib_checks:
        cargo(
            "clippy", "-p", crate, "--no-default-features", *extra, "--lib",
            "--", "-D", "warnings",
        )

    no_std_full_checks = [
        ("broomstick-core", []),
        ("broomstick-core", ["--features", "alloc,serde"]),
        ("broomstick-sum", []),
        ("broomstick-sum", ["--features", "serde"]),
        ("broomstick-simd", []),
        ("broomstick-stats", []),
        ("broomstick-stats", ["--features", "alloc,serde"]),
        ("broomstick-complex", []),
        ("broomstick-complex", ["--features", "serde"]),
        ("broomstick-roots", ["--features", "alloc"]),
        ("broomstick-roots", ["--features", "alloc,interval,complex"]),
        ("broomstick-views", ["--features", "alloc,serde"]),
        ("broomstick-differentiation", ["--features", "alloc,serde"]),
        ("broomstick-differentiation", ["--features", "alloc,complex,serde"]),
        ("broomstick-interval", []),
        ("broomstick-interval", ["--features", "serde"]),
        ("broomstick-interval", ["--features", "exact"]),
        ("broomstick-interval", ["--features", "exact,serde"]),
        ("broomstick-interpolation", []),
        ("broomstick-interpolation", ["--features", "complex,serde"]),
        ("broomstick-quadrature", []),
    ]
    for crate, extra in no_std_full_checks:
        cargo(
            "clippy", "-p", crate, "--no-default-features", *extra, "--all-targets",
            "--", "-D", "warnings",
        )
        cargo("test", "-p", crate, "--no-default-features", *extra)

    for feature in [
        "",
        *features,
        "serde",
        "core,serde",
        "sum,serde",
        "complex,serde",
        "differentiation,serde",
        "interpolation,serde",
        "interval,serde",
        "stats,serde",
        "views,alloc,serde",
        "full",
        "std,full,serde",
    ]:
        flags = ["-p", "broomstick", "--no-default-features"]
        if feature:
            flags.extend(["--features", feature])
        cargo("test", "--test", "features", *flags)
        cargo("doc", "--no-deps", *flags)

    with TemporaryDirectory(prefix="broomstick-consumer-") as directory:
        # A fresh doc directory excludes stale examples from removed or renamed items.
        project = Path(directory)
        target = project / "target"
        cargo("doc", "--workspace", "--all-features", "--no-deps", "--target-dir", str(target))
        check_consumer(project, features, examples, target / "doc" / "broomstick")

    # Verify each unpacked crate with only the transitive local siblings it uses.
    for package in [*packages.values(), facade]:
        needed = []
        queue = [dep["name"] for dep in package["dependencies"] if dep["name"] in packages]
        seen = set()

        while queue:
            dep_name = queue.pop(0)
            if dep_name in seen:
                continue
            seen.add(dep_name)
            needed.append(dep_name)
            for sub in packages[dep_name]["dependencies"]:
                if sub["name"] in packages and sub["name"] not in seen:
                    queue.append(sub["name"])

        patches = []
        for name in sorted(needed):
            patches.extend(["--config", f'patch.crates-io.{name}.path="crates/{name}"'])

        cargo("package", "-p", package["name"], "--all-features", "--allow-dirty", *patches)


if __name__ == "__main__":
    main()
