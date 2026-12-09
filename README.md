# VELURA ModelOps & Governance (`velura-modelops-governance`)

Milestone M3 of the VELURA Hybrid Cloud Banking MLOps platform:
- Dual-Plane Feature Contract & `Log-and-Wait` Delayed/Selective Labels (`fraud_model_v1`, pinned hash `1d096b978f0f8f1e5b44a3f3b1d24ac0f73c899c60828c410822a96691084cf8`)
- Full Model Portfolio `M01`–`M06` + ONNX parity + Colab GPU runner & Unity Catalog Registry
- 4 CI/CD/CT/CM Gates + exact 17-file `Model Release Evidence Pack` on S3 / `aws-emulator`
- Cosign/Trivy/Syft supply-chain gate & Human Approval -> Shadow -> Canary -> Auto-Rollback `< 60s`
- RTX 4060 AgentOps (`AIOps RCA Agent`, `ModelOps Drift & Compliance Agent`, Read-Only MCP, upstream PII/PAN redaction, `promptfoo` Drill A & B)
- `docs/OCB-MLOps-Maturity-and-SOP.md`

## Verification

```bash
uv sync --extra dev
uv run pytest -v
```
