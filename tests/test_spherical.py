import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from chelombus.utils.fingerprints import packed_ecfp4


def test_packed_ecfp4_alignment():
    smiles = ["CCO", "invalid", "F[C@H](Cl)Br", "[Na+].[Cl-]"]
    valid, packed = packed_ecfp4(smiles)
    np.testing.assert_array_equal(valid, [0, 2, 3])
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for row, i in zip(packed, valid):
        bits = generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles[i]))
        np.testing.assert_array_equal(row, np.packbits(bits))


@pytest.mark.parametrize("balanced", [False, True])
def test_fit_and_replay(tmp_path, balanced):
    torch = pytest.importorskip("torch")
    from chelombus import SphericalKMeans

    packed = np.random.default_rng(0).integers(256, size=(1200, 256), dtype=np.uint8)
    model = SphericalKMeans(3, device="cpu")
    if balanced:
        model.fit(packed[:600], packed[600:])  # 0.4 calling convention
    else:
        model.fit(packed[:600])
        assert not model.prices.any()
    assert model.balanced is balanced
    model.save(tmp_path / "model.npz")
    restored = SphericalKMeans.load(tmp_path / "model.npz", device="cpu")
    assert restored.balanced is balanced
    assert torch.equal(restored.centers, model.centers)
    assert torch.equal(restored.prices, model.prices)
    x = np.unpackbits(packed, axis=1).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    expected = (x @ model.centers.numpy().T - model.prices.numpy()).argmax(1)
    np.testing.assert_array_equal(restored.predict(packed), expected)
    with pytest.raises(ValueError, match="20,000,000"):
        SphericalKMeans(100_000, device="cpu").fit(packed, packed)


def test_balancing_requires_calibration_and_legacy_models_keep_it(tmp_path):
    pytest.importorskip("torch")
    from chelombus import SphericalKMeans

    train = np.zeros((400, 256), dtype=np.uint8)
    with pytest.raises(ValueError, match="calibration"):
        SphericalKMeans(2, balanced=True, device="cpu").fit(train)
    with pytest.raises(ValueError, match="disjoint"):
        SphericalKMeans(2, balanced=True, device="cpu").fit(train, train)
    path = tmp_path / "legacy.npz"
    np.savez(
        path, centers=np.eye(2, 2048, dtype=np.float32), prices=np.zeros(2, np.float32)
    )
    assert SphericalKMeans.load(path, device="cpu").balanced


def test_repair_with_competing_donors_and_representatives():
    torch = pytest.importorskip("torch")
    from chelombus.clustering.spherical import Representatives, SphericalKMeans

    model = SphericalKMeans(5, device="cpu")
    model.centers = torch.eye(5, 2048)
    model.prices = torch.zeros(5)
    packed = np.zeros((50, 256), np.uint8)
    packed[:, 0] = 128
    packed[::4, 0] |= 64
    labels, scores = model.predict(packed, return_similarity=True)
    reps = Representatives(model.k)
    reps.update(np.arange(50), labels, scores)
    sizes, rows = model.repair(labels, packed.__getitem__, reps)
    assert 5 <= sizes.min() <= sizes.max() <= 15
    np.testing.assert_array_equal(sizes, np.bincount(labels))
    np.testing.assert_array_equal(labels[rows], np.arange(5))
    x = np.unpackbits(packed, axis=1)
    scores = x[:, :5] / np.linalg.norm(x, axis=1, keepdims=True)
    for cid, row in enumerate(rows):
        assert scores[row, cid] == scores[labels == cid, cid].max()


@pytest.mark.parametrize("balanced", [False, True])
def test_ecfp_cli_to_nested_map(tmp_path, balanced):
    import json
    from pathlib import Path

    import pyarrow.parquet as pq

    torch = pytest.importorskip("torch")
    from chelombus._atlas.cli import main

    fixture = Path(__file__).resolve().parents[1] / "examples/assigned_molecules.csv"
    smiles = [line.split(",")[1] for line in fixture.read_text().splitlines()[1:]]
    source = tmp_path / "sample.smi"
    sample = smiles * (7 if balanced else 4)
    source.write_text(
        "bad_smiles bad_id\n"
        + "".join(f"{smi} M{i:04}\n" for i, smi in enumerate(sample))
    )
    out = tmp_path / "run"
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        main(
            [
                "cluster-ecfp4",
                *(["--balanced"] if balanced else []),
                "--input",
                str(source),
                "--output",
                str(out),
                "-k",
                "2",
                "--device",
                "cpu",
                "--workers",
                "1",
                "--id-col",
                "1",
                "--chunksize",
                "300",
                "--atlas",
                "--jobs",
                "1",
            ]
        )
    finally:
        torch.set_num_threads(previous)
    table = pq.read_table(out / "labels")
    assert sorted(table["id"].to_pylist()) == [f"M{i:04}" for i in range(len(sample))]
    assert set(table["cluster_id"].to_pylist()) == {0, 1}
    import csv
    from chelombus import SphericalKMeans

    saved = SphericalKMeans.load(out / "models/ecfp.npz", device="cpu")
    assert saved.balanced is balanced
    members = {r["id"]: r for r in table.to_pylist()}
    with (out / "representatives.csv").open() as f:
        reps = list(csv.DictReader(f))
    assert len(reps) == 2
    for row in reps:
        assert members[row["id"]] == {**row, "cluster_id": int(row["cluster_id"])}
    meta = json.loads((out / "atlas/metadata.json").read_bytes())
    assert meta["totalRows"] == len(table)
    assert (out / "atlas/index.html").is_file()
    assert len(list((out / "atlas/cluster").glob("*.bin"))) == 2
