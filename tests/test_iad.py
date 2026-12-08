import unittest
import numpy as np
import torch
import torch.nn.functional as F


def _make_synthetic_influence_vectors(n_benign=7, n_attacker=3, dim=512, seed=0):
    rng = np.random.default_rng(seed)
    benign_dir = rng.normal(size=dim)
    benign_dir /= np.linalg.norm(benign_dir)
    attack_dir = rng.normal(size=dim)
    attack_dir -= attack_dir.dot(benign_dir) * benign_dir
    attack_dir /= np.linalg.norm(attack_dir)

    rows = []
    labels = []
    for _ in range(n_benign):
        v = benign_dir + 0.05 * rng.normal(size=dim)
        rows.append(v)
        labels.append(0)
    for _ in range(n_attacker):
        v = attack_dir + 0.05 * rng.normal(size=dim)
        rows.append(v)
        labels.append(1)
    return torch.tensor(np.stack(rows), dtype=torch.float32), np.array(labels)


def _cosine_fallback_scores(vectors: torch.Tensor) -> torch.Tensor:
    mean_vector = vectors.mean(dim=0)
    cos = F.cosine_similarity(vectors, mean_vector.unsqueeze(0), dim=1)
    s = 1.0 - torch.relu(cos)
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    return s


def _pca_dc_scores(vectors: torch.Tensor, metric="l2") -> torch.Tensor:
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA
    from scipy.spatial.distance import cdist

    x = vectors.cpu().numpy()
    n = x.shape[0]
    n_comp = min(3, min(n, x.shape[1]) - 1)
    reduced = PCA(n_components=n_comp).fit_transform(x) if n_comp > 0 else x

    if metric == "cosine":
        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        normed = reduced / (norms + 1e-8)
        dist = 1.0 - normed @ normed.T
    else:
        dist = cdist(reduced, reduced, metric="euclidean")

    min_cluster_size = max(2, (n // 2) + 1)
    labels = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="precomputed",
        allow_single_cluster=True,
    ).fit_predict(dist)

    valid = labels[labels >= 0]
    scores = torch.ones(n)
    if len(valid) > 0:
        uniq, counts = np.unique(valid, return_counts=True)
        largest = uniq[np.argmax(counts)]
        scores[torch.from_numpy(labels == largest)] = 0.0
    else:
        scores.zero_()
    return scores


class IADDefenceTest(unittest.TestCase):
    def test_cosine_fallback_separates_attackers(self):
        vecs, truth = _make_synthetic_influence_vectors()
        scores = _cosine_fallback_scores(vecs).numpy()
        benign_mean = scores[truth == 0].mean()
        attack_mean = scores[truth == 1].mean()
        self.assertLess(benign_mean, attack_mean)

    def test_pca_dc_flags_only_attackers(self):
        try:
            import sklearn  # noqa: F401
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("sklearn/scipy not installed")

        vecs, truth = _make_synthetic_influence_vectors()
        scores = _pca_dc_scores(vecs, metric="l2").numpy()
        self.assertTrue((scores[truth == 0] < 0.5).all())
        self.assertTrue((scores[truth == 1] > 0.5).all())

    def test_influence_vector_direction_is_the_signal(self):
        vecs, truth = _make_synthetic_influence_vectors(n_benign=8, n_attacker=2)
        mean_vec = vecs.mean(dim=0, keepdim=True)
        cos = F.cosine_similarity(vecs, mean_vec, dim=1).numpy()
        self.assertGreater(cos[truth == 0].mean(), cos[truth == 1].mean())


if __name__ == "__main__":
    unittest.main()
