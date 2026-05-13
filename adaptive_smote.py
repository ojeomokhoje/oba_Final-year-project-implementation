import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances

class AdaptiveSMOTE:
    def __init__(self, 
                 sampling_strategy=0.2,
                 k_neighbors=5,
                 n_clusters=5,
                 boundary_threshold=0.3,
                 max_iter=5,
                 random_state=42):
        
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.n_clusters = n_clusters
        self.boundary_threshold = boundary_threshold
        self.max_iter = max_iter
        self.random_state = random_state

    # -------------------------------
    # Step 1: Separate classes
    # -------------------------------
    def _separate_classes(self, X, y):
        classes, counts = np.unique(y, return_counts=True)
        minority_class = classes[np.argmin(counts)]
        majority_class = classes[np.argmax(counts)]

        X_min = X[y == minority_class]
        X_maj = X[y == majority_class]

        return X_min, X_maj, minority_class, majority_class

    # -------------------------------
    # Step 2: Cluster minority
    # -------------------------------
    def _cluster_minority(self, X_min):
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        labels = kmeans.fit_predict(X_min)
        return labels

    # -------------------------------
    # Step 3: Compute density
    # -------------------------------
    def _compute_density(self, X_min, labels):
        densities = {}

        for cluster_id in np.unique(labels):
            cluster_points = X_min[labels == cluster_id]

            if len(cluster_points) < 2:
                densities[cluster_id] = 0.0
                continue

            nbrs = NearestNeighbors(n_neighbors=min(len(cluster_points), self.k_neighbors))
            nbrs.fit(cluster_points)
            distances, _ = nbrs.kneighbors(cluster_points)

            # average distance → inverse = density
            avg_dist = np.mean(distances)
            density = 1 / (avg_dist + 1e-5)

            densities[cluster_id] = density

        return densities

    # -------------------------------
    # Step 4: Sampling weights
    # -------------------------------
    def _compute_sampling_weights(self, densities):
        # lower density → more samples
        inv_density = {k: 1 / (v + 1e-5) for k, v in densities.items()}
        total = sum(inv_density.values())

        weights = {k: v / total for k, v in inv_density.items()}
        return weights

    # -------------------------------
    # Step 5: Generate samples
    # -------------------------------
    def _generate_samples(self, X_cluster, n_samples):
        samples = []

        if len(X_cluster) < 2:
            return np.array(samples)

        nbrs = NearestNeighbors(n_neighbors=min(len(X_cluster), self.k_neighbors))
        nbrs.fit(X_cluster)

        for _ in range(n_samples):
            idx = np.random.randint(0, len(X_cluster))
            x_i = X_cluster[idx]

            neighbors = nbrs.kneighbors([x_i], return_distance=False)[0]
            nn = X_cluster[np.random.choice(neighbors)]

            lam = np.random.rand()
            x_new = x_i + lam * (nn - x_i)

            samples.append(x_new)

        return np.array(samples)

    # -------------------------------
    # Step 6: Boundary filtering
    # -------------------------------
    def _filter_boundary(self, X_syn, X_min, X_maj):
        if len(X_syn) == 0:
            return X_syn

        filtered = []

        for x in X_syn:
            dist_min = np.min(pairwise_distances([x], X_min))
            dist_maj = np.min(pairwise_distances([x], X_maj))

            # keep only if closer to minority than majority
            if dist_min < dist_maj * self.boundary_threshold:
                filtered.append(x)

        return np.array(filtered)

    # -------------------------------
    # Main function
    # -------------------------------
    def fit_resample(self, X, y):
        X_min, X_maj, min_class, maj_class = self._separate_classes(X, y)

        target_min_size = int(len(X_maj) * self.sampling_strategy)
        needed_samples = target_min_size - len(X_min)

        if needed_samples <= 0:
            return X, y

        labels = self._cluster_minority(X_min)
        densities = self._compute_density(X_min, labels)
        weights = self._compute_sampling_weights(densities)

        synthetic_samples = []

        #for cluster_id, weight in weights.items():
        #    cluster_points = X_min[labels == cluster_id]

        #    n_samples_cluster = int(weight * needed_samples)

        #    X_syn = self._generate_samples(cluster_points, n_samples_cluster)

            # precision control happens here
        #    X_syn = self._filter_boundary(X_syn, X_min, X_maj)

        #    if len(X_syn) > 0:
        #        synthetic_samples.append(X_syn)

        #if len(synthetic_samples) == 0:
        #    return X, y
        for cluster_id, weight in weights.items():
            cluster_points = X_min[labels == cluster_id]

            # optional: initial density
            densities = self._compute_density(X_min, labels)
            target_density = np.percentile(list(densities.values()), 75)

            cluster_syn = []
            while True:

                # 🔹 Step 1: generate SMALL batch
                batch_size = max(10, int(0.1 * len(cluster_points)))
                X_syn = self._generate_samples(cluster_points, batch_size)

        # 🔹 Step 2: filter
                X_syn_filtered = self._filter_boundary(X_syn, X_min, X_maj)

        # 🔹 Step 3: acceptance ratio
                acceptance_ratio = len(X_syn_filtered) / (len(X_syn) + 1e-5)

                if len(X_syn_filtered) > 0:
                    cluster_syn.append(X_syn_filtered)
            # 🔹 Step 4: update cluster (important)
                    cluster_points = np.vstack([cluster_points, X_syn_filtered])

        # 🔹 Step 5: recompute density (optional but powerful)
                nbrs = NearestNeighbors(n_neighbors=min(len(cluster_points), self.k_neighbors))
                nbrs.fit(cluster_points)
                distances, _ = nbrs.kneighbors(cluster_points)
                avg_dist = np.mean(distances)
                density = 1 / (avg_dist + 1e-5)
                if density >= target_density:
                    break
        # condition 2: quality dropping
                if acceptance_ratio < 0.1:
                    break
            if len(cluster_syn) > 0:
                synthetic_samples.append(np.vstack(cluster_syn))
        if len(synthetic_samples) == 0:
            return X, y

        X_syn_total = np.vstack(synthetic_samples)
        y_syn = np.full(len(X_syn_total), min_class)

        X_resampled = np.vstack((X, X_syn_total))
        y_resampled = np.hstack((y, y_syn))

        return X_resampled, y_resampled