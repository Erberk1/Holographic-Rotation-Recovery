import argparse
import hashlib
import io
import json
import ssl
import tarfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BUNNY = {
    "source": "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz",
    "member": "bunny/reconstruction/bun_zipper.ply",
    "sha256": "b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe",
    "credit": "Stanford University Computer Graphics Laboratory",
    "terms": "https://graphics.stanford.edu/data/3Dscanrep/",
}
SPMC_COMMIT = "4044de8e34ad0c9c2b69abd67ef63d44cd7c5352"
SPMC_URL = (
    "https://raw.githubusercontent.com/ARLab-VT/Robust-Vector-Set-Alignment/"
    + SPMC_COMMIT + "/vector_alignment_utils.py"
)
SPMC_SHA256 = "6d851abc8c0adce3df2135eca8a4d219a87359fdfe967b669fd03847ca85c1b4"


def download(url):
    context = ssl.create_default_context()
    system_roots = Path("/etc/ssl/cert.pem")
    if not context.get_ca_certs() and system_roots.is_file():
        context.load_verify_locations(cafile=str(system_roots))
    with urllib.request.urlopen(url, timeout=120, context=context) as response:
        return response.read()


def verified(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Downloaded file does not match the recorded SHA-256 hash.")
    return data


def prepare_bunny():
    destination = ROOT / "data/bunny.ply"
    if destination.exists():
        verified(destination.read_bytes(), BUNNY["sha256"])
    else:
        # Read only the mesh used by the experiments from Stanford's archive.
        with tarfile.open(fileobj=io.BytesIO(download(BUNNY["source"])), mode="r:gz") as archive:
            with archive.extractfile(BUNNY["member"]) as member:
                data = verified(member.read(), BUNNY["sha256"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    destination.with_name("bunny_source.json").write_text(json.dumps(BUNNY, indent=2) + "\n")
    print("Stanford bunny verified.")


def prepare_comparators():
    destination = ROOT / "vendor/vector_alignment_utils.py"
    data = destination.read_bytes() if destination.exists() else download(SPMC_URL)
    verified(data, SPMC_SHA256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    print("Authors' SPMC/FRS source verified at commit " + SPMC_COMMIT + ".")


def main():
    parser = argparse.ArgumentParser(description="Download and verify the experiment inputs from their original sources.")
    parser.add_argument("--comparators", action="store_true", help="also fetch the authors' pinned SPMC/FRS implementation")
    args = parser.parse_args()
    prepare_bunny()
    if args.comparators:
        prepare_comparators()


if __name__ == "__main__":
    main()
