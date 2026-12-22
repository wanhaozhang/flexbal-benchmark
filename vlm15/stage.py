"""Stage an isolated DeepEP controller, never altering the P50 checkout or config."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_ROUTE = "6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8"
OLD_META = "3079c4839b2e2f0920fa2e37e956c26e66006226c1e59079d35bd5e5ec66fd7f"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected DeepEP controller revision near {old}")
    return text.replace(old, new)


def stage(source, dest, data, config, remote):
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    inputs = frozen["inputs"]
    for key in ("route", "meta"):
        if hashlib.sha256((data / inputs[key]).read_bytes()).hexdigest() != inputs[key+"_sha256"]:
            raise ValueError("Unexpected " + key)
    for path in source.iterdir():
        if path.suffix in (".py", ".sh", ".tpl") and not path.name.startswith("test_"):
            shutil.copyfile(path, dest / path.name)
    protocol = dest / "protocol.py"
    text = protocol.read_text(encoding="utf8")
    for old, new in (("routes/dev_p50_corr.npy", inputs["route"]), ("meta/dev_p50_corr.npz", inputs["meta"]),
                     (OLD_ROUTE, inputs["route_sha256"]), (OLD_META, inputs["meta_sha256"]),
                     ("return ROUTE, META, 57075", f"return ROUTE, META, {frozen['rank_peak_rows']}")):
        text = replace(text, old, new)
    protocol.write_bytes(text.replace("200B P50 with", "200B VLM15-S18 with").encode())
    controller = dest / "controller.py"
    text = controller.read_text(encoding="utf8")
    text = replace(text, 'else "P50corr"', 'else "VLM15-S18"')
    text = replace(text, 'else "p50"', 'else "vlm15-s18"')
    text = replace(text, 'require(case == "p50" or', 'require(case == "vlm15-s18" or')
    text = replace(text, 'HERE.parent / "p50.local.json"', 'HERE / "vlm15.local.json"')
    text = replace(text, '    inputs = config["inputs"]',
                   '    inputs = config["inputs"]\n'
                   '    require(inputs["route"] == "routes/vlm15_s18.npy" and '
                   'config["candidate"].get("build_mode") == "flexbal_train", "Need VLM15-S18 flexbal_train")')
    text = replace(text, '        self.nodes = select_cohort(',
                   '        require(self.args.model in (None, "200b") and '
                   'self.args.train_policy in (None, CURRENT_REPLAY), "Only 200B FP32 replay")\n'
                   '        self.nodes = select_cohort(')
    controller.write_bytes(text.replace("200B P50,", "200B VLM15-S18,").encode())
    if config:
        cfg = json.loads(config.read_text(encoding="utf-8-sig"))
        if cfg["candidate"]["build_mode"] != "flexbal_train":
            raise ValueError("Expected flexbal_train release")
        cfg.update(inputs=dict(inputs, directory=remote), train_policy="fp32_bf16_replay",
                   prebuilt_only=True, timer_detail=False)
        # The patched controller is identified by the protocol file digest.
        cfg.pop("controller_commit", None)
        (dest / "vlm15.local.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p50", type=Path, required=True, help="DeepEP experiments/megamoe/scripts/p50")
    parser.add_argument("--config", type=Path, help="Prepared P50 lab config, kept private")
    parser.add_argument("--remote-dir", help="Absolute Linux path containing routes/ and meta/")
    parser.add_argument("--out", type=Path, default=HERE / "staged")
    args = parser.parse_args()
    if bool(args.config) != bool(args.remote_dir):
        parser.error("Pass --config and --remote-dir together")
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as tmp:
        dest = Path(tmp) / "controller"
        dest.mkdir()
        stage(args.p50, dest, HERE / "out", args.config, args.remote_dir)
        subprocess.run([sys.executable, "-B", str(HERE / "check.py"), str(dest)], check=True)
        dest.rename(args.out)
    print(args.out.resolve())
