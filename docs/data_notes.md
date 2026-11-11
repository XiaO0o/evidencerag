# Data notes

## Source

| | |
| --- | --- |
| Dataset | QASPER: A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers (Dasigi et al., 2021), [arXiv:2105.03011](https://arxiv.org/abs/2105.03011) |
| Version | 0.3, as stated in the README files inside the archives |
| Origin | Official raw archives published by the dataset authors (AllenAI) |
| License | CC BY 4.0 according to the [dataset card](https://huggingface.co/datasets/allenai/qasper); the archives themselves contain no license file |
| Retrieved | 2026-11-11 |
| Archives last modified on the server | 2022-03-25 |

The pinned URLs and digests live in `src/evidencerag/qasper_source.py`; the tables below are a readable copy of them.

### Archives

| URL | Bytes | SHA-256 |
| --- | --- | --- |
| `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz` | 10,835,856 | `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a` |
| `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz` | 3,865,061 | `72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72` |

### Extracted files

| File | From | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `qasper-train-v0.3.json` | train-dev | 31,969,387 | `9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4` |
| `qasper-dev-v0.3.json` | train-dev | 11,398,686 | `2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93` |
| `README.md` | train-dev | 4,099 | `199ab78533b6155efd0af39614e61fb24c1d5ef6d907a5990dede570fd629b75` |
| `qasper-test-v0.3.json` | test-and-evaluator | 18,078,957 | `6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5` |
| `qasper_evaluator.py` | test-and-evaluator | 6,345 | `781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe` |
| `README-test.md` | test-and-evaluator | 916 | `64616ee7ee72494afe5cd8296ab8d1f30b134c8a3aafa556d035ec7c9b97414c` |

## How to reproduce

```bash
python scripts/download_qasper.py
```

The script downloads both archives into `data/raw/qasper-v0.3/archives/`, checks each archive against its SHA-256, extracts it into `data/raw/qasper-v0.3/`, and checks every extracted file. Any mismatch stops the script with an error. Re-running it downloads nothing if the files are already present and verified.

`data/` is git-ignored: the repository pins the data by digest and does not redistribute it.

## Rules for using the splits

- The test file is downloaded so that its digest is pinned, but it is not opened until the final held-out evaluation. The dataset's own `README-test.md` asks for the same.
- Figure and table images are separate downloads and are not used; only their captions are present in the JSON.

## Not covered yet

Dataset structure and statistics (papers, questions, answers, evidence, paragraph lengths, split overlap) are the next task and will be added here together with the script that produces each number.
