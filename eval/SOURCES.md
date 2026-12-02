# Evaluation documents

Public documents used by the retrieval evaluation (`scripts/evaluate_retrieval.py`).
All were downloaded on 2026-11-27 and are kept unchanged: the evaluation uploads
them through the real pipeline (extract, chunk, embed).

They were chosen to be published in 2026, after the embedding and reranker
models were trained, so those models have not seen them.

| File | Publisher | Title | Date | Pages | Size |
|---|---|---|---|---|---|
| `employee-handbook-2026.pdf` | City of Jonesboro, Arkansas | 2026 Employee Handbook | revised July 2026 | 59 | 0.9 MB |
| `personnel-rules-2026.pdf` | City of Los Altos, California | Personnel Rules and Regulations | file created January 2026 | 116 | 1.4 MB |
| `benefits-guide-2026.pdf` | Harris County, Texas | 2026 Employee Benefits Guide | 2026 | 48 | 11.3 MB |
| `travel-policy-2026.pdf` | The California State University | Travel and Business Expense Payments Policy | effective 2026-02-27 | 51 | 0.7 MB |
| `information-security-policy-2026.pdf` | Polycab India Limited | Information Security Policy v1.0 (marked "Public") | 2026-09-30 | 33 | 0.6 MB |

## Where they came from

- `employee-handbook-2026.pdf`: https://www.jonesboroar.gov/DocumentCenter/View/11357/2026-Employee-Handbook-PDF
- `personnel-rules-2026.pdf`: https://www.losaltosca.gov/DocumentCenter/View/2321/Los-Altos-Personnel-Regulations-2026-PDF
- `benefits-guide-2026.pdf`: https://benefitsathctx.com/wp-content/uploads/2026/07/HC-1653-Employee-Guide-2026_FINAL-Singles_WEB.pdf
- `travel-policy-2026.pdf`: https://www.cpp.edu/fas/university-accounting-services/docs/travel/csu_travel_and_business_expense_payments_policy_effective_2026-02-27.pdf
- `information-security-policy-2026.pdf`: https://cms.polycab.com/media/inhhpsoc/information_security_policy-v10.pdf

## Checksums (SHA-256)

If a file is missing, download it from its URL; the checksum must match, or the
publisher has changed the document and the labelled questions may no longer fit.

```
667d69f55b64c5d0044b827ed17247125e2f3cfabfc85862e765d1ba8afef5d7  employee-handbook-2026.pdf
fbeb176a5deac1edf8a76737ebb684fc6c309626d41c8791bbdb0578b4e2d58d  personnel-rules-2026.pdf
22c0063bc4b52d7e06d0457de27291e9f82292c7ef1fe15a9ce0dd7884c53f9e  benefits-guide-2026.pdf
886c9a518a3d45639ceeedcf1b0a056ae5d0cd177cba6f036f02321bf8555194  travel-policy-2026.pdf
255f54e9508b31b191a1fa7fa1947d85766c0a49106f5add94768529bbb3c635  information-security-policy-2026.pdf
```

Check them with `cd eval/documents && sha256sum *.pdf` and compare.
