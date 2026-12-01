"""Encrypt an editable presentation bundle for the public Pages repository.

Requires cryptography. Keep the editable bundle outside the public checkout.
"""

import argparse
import base64
import getpass
import gzip
import hashlib
import json
import secrets
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


ROOT = Path(__file__).resolve().parent.parent
PROPOSAL = ROOT / "proposal" / "content.json"


def aes_for(password, envelope):
    salt = base64.b64decode(envelope["salt"])
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, envelope["iter"], dklen=32)
    return AESGCM(key)


def encode(data):
    return base64.b64encode(data).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the private editable JSON bundle")
    parser.add_argument("--extract", action="store_true", help="Write an editable bundle to a new file")
    parser.add_argument("--pdf", type=Path, help="Bundle an A4 PDF of the corresponding notes")
    args = parser.parse_args()
    password = getpass.getpass("Research notes password: ")

    if args.extract:
        envelope = json.loads(PROPOSAL.read_text(encoding="utf-8"))
        plaintext = aes_for(password, envelope).decrypt(
            base64.b64decode(envelope["iv"]),
            base64.b64decode(envelope["ct"]),
            envelope["aad"].encode(),
        )
        source = json.loads(gzip.decompress(plaintext))
        source.pop("pdf", None)
        with args.source.open("x", encoding="utf-8") as target:
            json.dump(source, target, ensure_ascii=False, indent=2)
            target.write("\n")
        return

    reference = json.loads((ROOT / "data" / "site.json").read_text(encoding="utf-8"))
    aes = aes_for(password, reference)
    # Verify the password before using it to publish a new envelope.
    aes.decrypt(base64.b64decode(reference["iv"]), base64.b64decode(reference["ct"]), reference["aad"].encode())

    source = json.loads(args.source.read_text(encoding="utf-8"))
    if not source.get("slides") or "figures" not in source or "appendix" not in source:
        parser.error("The source must contain slides, figures, and appendix.")
    if args.pdf:
        pdf = args.pdf.read_bytes()
        if not pdf.startswith(b"%PDF-"):
            parser.error("--pdf must be a PDF document.")
        source["pdf"] = encode(pdf)
    plaintext = gzip.compress(json.dumps(source, ensure_ascii=False, separators=(",", ":")).encode())
    nonce = secrets.token_bytes(12)
    aad = "topic-mobility-notes:discussion:v2"
    ciphertext = aes.encrypt(nonce, plaintext, aad.encode())
    envelope = {"salt": reference["salt"], "iter": reference["iter"], "iv": encode(nonce),
                "aad": aad, "enc": "gzip", "ct": encode(ciphertext)}
    PROPOSAL.write_text(json.dumps(envelope, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
