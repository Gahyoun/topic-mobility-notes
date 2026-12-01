"""Encrypt an editable proposal HTML fragment for the public Pages repository.

Requires cryptography. Keep the editable fragment outside the public checkout.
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
    parser.add_argument("source", type=Path, help="Path to the private editable HTML fragment")
    parser.add_argument("--extract", action="store_true", help="Write an editable fragment to a new file")
    args = parser.parse_args()
    password = getpass.getpass("Research notes password: ")

    if args.extract:
        envelope = json.loads(PROPOSAL.read_text(encoding="utf-8"))
        plaintext = aes_for(password, envelope).decrypt(
            base64.b64decode(envelope["iv"]),
            base64.b64decode(envelope["ct"]),
            envelope["aad"].encode(),
        )
        with args.source.open("x", encoding="utf-8") as target:
            target.write(json.loads(gzip.decompress(plaintext))["html"])
        return

    reference = json.loads((ROOT / "data" / "site.json").read_text(encoding="utf-8"))
    aes = aes_for(password, reference)
    # Verify the password before using it to publish a new envelope.
    aes.decrypt(base64.b64decode(reference["iv"]), base64.b64decode(reference["ct"]), reference["aad"].encode())

    source = args.source.read_text(encoding="utf-8")
    plaintext = gzip.compress(json.dumps({"html": source}, ensure_ascii=False).encode())
    nonce = secrets.token_bytes(12)
    aad = "topic-mobility-notes:proposal:v1"
    ciphertext = aes.encrypt(nonce, plaintext, aad.encode())
    envelope = {"salt": reference["salt"], "iter": reference["iter"], "iv": encode(nonce),
                "aad": aad, "enc": "gzip", "ct": encode(ciphertext)}
    PROPOSAL.write_text(json.dumps(envelope, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
