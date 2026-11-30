"""Fetch the four upstream LongTails modules used by the paper."""

from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

UPSTREAM_DIR = Path(__file__).resolve().parent / ".lake" / "longtails"
UPSTREAM_URL = "https://github.com/k3nfalt/longtails.git"
UPSTREAM_REV = "2154f61c04612a198e4d162f253d795e3c8ab18a"
UPSTREAM_FILES = {
    "LongTails/Proofs/CompositeProx.lean": "6cba5c7100bd61c050ba086de2497d54c0b553cab0b5c21dfde7af0df2c8ea5b",
    "LongTails/Proofs/Execution.lean": "4d80592a0f71a7f9a9dcf22f6536b4b508d221d639423a45f3abc1892135d3b7",
    "LongTails/Proofs/NearZeroSumCalculus.lean": "7832a0ddf5d8232b6d30feddd79a5a603f08d0c377b2e609b771b5825171d596",
    "LongTails/Template.lean": "8989914af623564641c4a5f6bd25561d67d01de702ce41690761b2eb995f335e",
}


def install_longtails():
    missing = []
    for name, digest in UPSTREAM_FILES.items():
        path = UPSTREAM_DIR / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            missing.append(name)
    if not missing:
        return

    with TemporaryDirectory() as temp:
        git = ["git", "-C", temp]
        subprocess.run([*git, "init", "--quiet"], check=True)
        subprocess.run([*git, "fetch", "--quiet", "--depth", "1", UPSTREAM_URL, UPSTREAM_REV],
                       check=True)
        for name in missing:
            source = subprocess.check_output([*git, "show", f"{UPSTREAM_REV}:{name}"])
            if sha256(source).hexdigest() != UPSTREAM_FILES[name]:
                raise SystemExit(f"Unexpected SHA-256 for {name} at LongTails revision {UPSTREAM_REV}")
            path = UPSTREAM_DIR / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source)
    print(f"Installed LongTails support files from {UPSTREAM_REV}.")


if __name__ == "__main__":
    install_longtails()
