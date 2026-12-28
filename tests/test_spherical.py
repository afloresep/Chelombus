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


def test_fit_and_replay(tmp_path):
    torch = pytest.importorskip("torch")
    from chelombus import SphericalKMeans

    packed = np.random.default_rng(0).integers(256, size=(1200, 256), dtype=np.uint8)
    model = SphericalKMeans(3, device="cpu").fit(packed[:600], packed[600:])
    model.save(tmp_path / "model.npz")
    restored = SphericalKMeans.load(tmp_path / "model.npz", device="cpu")
    assert torch.equal(restored.centers, model.centers)
    assert torch.equal(restored.prices, model.prices)
    x = np.unpackbits(packed, axis=1).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    expected = (x @ model.centers.numpy().T - model.prices.numpy()).argmax(1)
    np.testing.assert_array_equal(restored.predict(packed), expected)
    with pytest.raises(ValueError, match="20,000,000"):
        SphericalKMeans(100_000, device="cpu").fit(packed, packed)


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


def test_ecfp_cli_to_nested_map(tmp_path):
    import json
    from pathlib import Path

    import pyarrow.parquet as pq

    torch = pytest.importorskip("torch")
    from chelombus._atlas.cli import main

    fixture = Path(__file__).resolve().parents[1] / "examples/assigned_molecules.csv"
    smiles = [line.split(",")[1] for line in fixture.read_text().splitlines()[1:]]
    source = tmp_path / "sample.smi"
    source.write_text("".join(f"{smi} M{i:04}\n" for i, smi in enumerate(smiles * 7)))
    out = tmp_path / "run"
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        main(
            [
                "cluster-ecfp4",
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
    assert sorted(table["id"].to_pylist()) == [
        f"M{i:04}" for i in range(len(smiles) * 7)
    ]
    assert set(table["cluster_id"].to_pylist()) == {0, 1}
    meta = json.loads((out / "atlas/metadata.json").read_bytes())
    assert meta["totalRows"] == len(table)
    assert (out / "atlas/index.html").is_file()
    assert len(list((out / "atlas/cluster").glob("*.bin"))) == 2
