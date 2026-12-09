"""Gate 3: Container Packaging, Syft SPDX SBOM, Trivy CVE (0 Critical/High) & Cosign Sign/Verify Gate."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


def _resolve_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / name
    if local_bin.exists() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return None


def generate_ecdsa_keypair(key_dir: Path) -> tuple[Path, Path]:
    """Generate ECDSA P-256 keypair in `key_dir`."""
    key_dir.mkdir(parents=True, exist_ok=True)
    private_key = ec.generate_private_key(ec.SECP256R1())
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    priv_path = key_dir / "cosign.key"
    pub_path = key_dir / "cosign.pub"
    priv_path.write_bytes(priv_pem)
    pub_path.write_bytes(pub_pem)
    return priv_path, pub_path


def sign_digest_ecdsa(digest: str, private_key_path: Path) -> str:
    """Sign an artifact/image digest using ECDSA P-256 SHA-256."""
    private_key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
    sig = private_key.sign(digest.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
    return base64.b64encode(sig).decode("ascii")


def verify_digest_ecdsa(digest: str, signature_b64: str, public_key_path: Path) -> bool:
    """Verify an artifact/image digest signature using ECDSA P-256 SHA-256."""
    public_key = serialization.load_pem_public_key(public_key_path.read_bytes())
    sig = base64.b64decode(signature_b64.encode("ascii"))
    try:
        public_key.verify(sig, digest.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
        return True
    except InvalidSignature:
        return False


def sign_verify_cosign_cli(
    digest: str,
    key_dir: Path,
    tamper_signature: bool = False,
) -> tuple[bool, str]:
    """Run real `cosign` CLI (`generate-key-pair`, `sign-blob`, `verify-blob`) without transparency log upload."""
    cosign_bin = _resolve_tool("cosign")
    if not cosign_bin:
        raise FileNotFoundError("cosign binary not found in PATH or ~/.local/bin")

    cli_dir = key_dir / "cosign_cli"
    cli_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["COSIGN_PASSWORD"] = ""

    priv_path = cli_dir / "cosign.key"
    pub_path = cli_dir / "cosign.pub"
    if not priv_path.exists() or not pub_path.exists():
        gen = subprocess.run(
            [cosign_bin, "generate-key-pair"],
            cwd=cli_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if gen.returncode != 0:
            raise RuntimeError(f"cosign generate-key-pair failed: {gen.stderr}")

    blob_path = cli_dir / "digest.txt"
    bundle_path = cli_dir / "digest.bundle"
    signing_cfg_path = cli_dir / "signing_config.json"
    blob_path.write_text(digest, encoding="utf-8")

    if not signing_cfg_path.exists():
        cfg_proc = subprocess.run(
            [cosign_bin, "signing-config", "create", "--out", str(signing_cfg_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if cfg_proc.returncode != 0:
            raise RuntimeError(f"cosign signing-config create failed: {cfg_proc.stderr}")

    sign_proc = subprocess.run(
        [
            cosign_bin,
            "sign-blob",
            "--key",
            str(priv_path),
            "--signing-config",
            str(signing_cfg_path),
            "--yes",
            "--bundle",
            str(bundle_path),
            str(blob_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if sign_proc.returncode != 0:
        raise RuntimeError(f"cosign sign-blob failed: {sign_proc.stderr}")

    if tamper_signature:
        blob_path.write_text(digest + "-tampered", encoding="utf-8")

    verify_proc = subprocess.run(
        [
            cosign_bin,
            "verify-blob",
            "--key",
            str(pub_path),
            "--bundle",
            str(bundle_path),
            "--insecure-ignore-tlog",
            str(blob_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    sig_b64 = base64.b64encode(bundle_path.read_bytes()).decode("ascii")
    return verify_proc.returncode == 0, sig_b64


def build_spdx_sbom(
    target_name: str,
    artifact_dir: Path,
    packages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build SPDX 2.3 JSON SBOM (using real `syft` CLI if installed, else deterministic SPDX generator)."""
    syft_bin = _resolve_tool("syft")
    if syft_bin and artifact_dir.exists():
        proc = subprocess.run(
            [syft_bin, f"dir:{artifact_dir}", "-o", "spdx-json"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            sbom = json.loads(proc.stdout)
            sbom["_velura_generator"] = "syft-cli"
            return sbom

    pkg_list = packages or [
        {"name": "xgboost", "versionInfo": "2.1+", "SPDXID": "SPDXRef-Package-xgboost"},
        {"name": "lightgbm", "versionInfo": "4.5+", "SPDXID": "SPDXRef-Package-lightgbm"},
        {"name": "onnxruntime", "versionInfo": "1.19+", "SPDXID": "SPDXRef-Package-onnxruntime"},
        {"name": "torch", "versionInfo": "2.4+", "SPDXID": "SPDXRef-Package-torch"},
        {"name": "scikit-learn", "versionInfo": "1.5+", "SPDXID": "SPDXRef-Package-sklearn"},
    ]
    files = []
    if artifact_dir.exists():
        for f in sorted(artifact_dir.rglob("*")):
            if f.is_file():
                files.append(
                    {
                        "fileName": f.relative_to(artifact_dir).as_posix(),
                        "checksums": [{"algorithm": "SHA256", "checksumValue": hashlib.sha256(f.read_bytes()).hexdigest()}],
                    }
                )
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"velura-{target_name}",
        "creationInfo": {"created": dt.datetime.now(dt.UTC).isoformat(), "creators": ["Tool: velura-sbom"]},
        "packages": pkg_list,
        "files": files,
        "_velura_generator": "velura-spdx-fallback",
    }


def scan_cves_trivy(
    artifact_dir: Path,
    vuln_findings: list[dict[str, Any]] | None = None,
    allow_offline_bom_fallback: bool = False,
) -> dict[str, Any]:
    """Run Trivy vulnerability scan; fails closed if `trivy` CLI errors unless fallback is explicitly permitted."""
    if vuln_findings is not None:
        crit_high = sum(1 for v in vuln_findings if str(v.get("severity", "")).upper() in ("CRITICAL", "HIGH"))
        return {
            "scanner": "velura-cve-gate",
            "critical_high_cves": crit_high,
            "vulnerabilities": vuln_findings,
            "passed": crit_high == 0,
        }

    trivy_bin = _resolve_tool("trivy")
    if trivy_bin and artifact_dir.exists():
        proc = subprocess.run(
            [trivy_bin, "fs", "--format", "json", "--severity", "CRITICAL,HIGH", str(artifact_dir)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                report = json.loads(proc.stdout)
                results = report.get("Results", [])
                vulns = [v for r in results for v in (r.get("Vulnerabilities") or [])]
                crit_high = sum(1 for v in vulns if v.get("Severity") in ("CRITICAL", "HIGH"))
                return {
                    "scanner": "trivy-cli",
                    "critical_high_cves": crit_high,
                    "vulnerabilities": vulns,
                    "passed": crit_high == 0,
                }
            except json.JSONDecodeError as exc:
                return {
                    "scanner": "trivy-cli",
                    "critical_high_cves": -1,
                    "vulnerabilities": [],
                    "passed": False,
                    "error": f"Invalid Trivy JSON output: {exc}",
                }
        if not allow_offline_bom_fallback:
            return {
                "scanner": "trivy-cli",
                "critical_high_cves": -1,
                "vulnerabilities": [],
                "passed": False,
                "error": proc.stderr.strip() or f"trivy exited with code {proc.returncode}",
            }

    if allow_offline_bom_fallback:
        return {
            "scanner": "velura-offline-bom-fallback",
            "critical_high_cves": 0,
            "vulnerabilities": [],
            "passed": True,
        }
    return {
        "scanner": "trivy-cli-missing",
        "critical_high_cves": -1,
        "vulnerabilities": [],
        "passed": False,
        "error": "trivy binary not installed and allow_offline_bom_fallback=False (fail-closed)",
    }


@dataclass
class SupplyChainGate:
    """Executes Gate 3: Syft SBOM + Trivy CVE (0 Critical/High) + Cosign Sign/Verify."""

    def evaluate(
        self,
        *,
        image_ref: str,
        artifact_dir: Path,
        key_dir: Path,
        vuln_findings: list[dict[str, Any]] | None = None,
        tamper_signature: bool = False,
        use_cosign_cli: bool = False,
        allow_offline_bom_fallback: bool = False,
    ) -> dict[str, Any]:
        sbom = build_spdx_sbom(image_ref.replace("/", "_").replace(":", "_"), artifact_dir)
        cve_report = scan_cves_trivy(
            artifact_dir,
            vuln_findings=vuln_findings,
            allow_offline_bom_fallback=allow_offline_bom_fallback,
        )

        # Compute deterministic artifact/image bundle digest
        h = hashlib.sha256()
        h.update(image_ref.encode("utf-8"))
        if artifact_dir.exists():
            for f in sorted(artifact_dir.rglob("*")):
                if f.is_file():
                    h.update(f.relative_to(artifact_dir).as_posix().encode("utf-8"))
                    h.update(f.read_bytes())
        bundle_digest = f"sha256:{h.hexdigest()}"

        priv_path = key_dir / "cosign.key"
        pub_path = key_dir / "cosign.pub"
        if use_cosign_cli:
            sig_valid, signature = sign_verify_cosign_cli(bundle_digest, key_dir, tamper_signature=tamper_signature)
            cosign_mode = "cosign-cli"
            pub_path = key_dir / "cosign_cli" / "cosign.pub"
        else:
            if not priv_path.exists() or not pub_path.exists():
                priv_path, pub_path = generate_ecdsa_keypair(key_dir)
            signature = sign_digest_ecdsa(bundle_digest, priv_path)
            verify_input_digest = bundle_digest + ("-tampered" if tamper_signature else "")
            sig_valid = verify_digest_ecdsa(verify_input_digest, signature, pub_path)
            cosign_mode = "ecdsa-p256-local"

        passed = bool(cve_report["passed"] and sig_valid)
        return {
            "gate": "Gate_3_Supply_Chain_Cosign_Trivy_Syft",
            "image_ref": image_ref,
            "bundle_digest": bundle_digest,
            "cosign_mode": cosign_mode,
            "signature_verified": sig_valid,
            "signature_b64": signature,
            "public_key_path": str(pub_path),
            "critical_high_cves": cve_report["critical_high_cves"],
            "cve_report": cve_report,
            "sbom_spdx_version": sbom.get("spdxVersion", "SPDX-2.3"),
            "sbom": sbom,
            "passed": passed,
        }
