import torch

import numpy as np

from scipy.optimize import linear_sum_assignment as linear_assignment

from sklearn.cluster import DBSCAN

from sklearn.decomposition import PCA




device = torch.device("cuda")
def squared_distance(X, Y=None):
    '''
    Calculates the pairwise distance between points in X and Y

    X:          n x d matrix
    Y:          m x d matrix
    W:          affinity -- if provided, we normalize the distance

    returns:    n x m matrix of all pairwise squared Euclidean distances
    '''
    if Y is None:
        Y = X
    X1 = X.unsqueeze(1).to(device)  # Shape: (n, 1, d)
    Y1 = Y.unsqueeze(0).to(device)  # Shape: (1, m, d)
    DXY = torch.sum((X1 - Y1) ** 2, dim=-1).to(device)
    return DXY

def get_S_anchor(Dsort, Didx, neibor):
    Dsort = -Dsort.to(device)
    Didx = Didx.to(device)
    Xshape = Dsort.shape

    colidx = Didx[:, 1:neibor]
    colidx = colidx.unsqueeze(-1)

    rowidx = torch.unsqueeze(torch.unsqueeze(torch.arange(0, Xshape[0], device=device), dim=-1), dim=-1)
    rowidx = rowidx.repeat(1, colidx.shape[-2], 1)
    idx = torch.reshape(torch.cat([rowidx, colidx], dim=-1), [-1, 2])

    valuek = -Dsort[:, 1:neibor]
    valuekk = -Dsort[:, neibor]
    valuekk = valuekk.unsqueeze(-1).repeat(1, valuek.shape[-1])

    valuesum = torch.sum(valuek, dim=-1, keepdim=True)
    valuesum = valuesum.repeat(1, valuek.shape[-1])

    valuek = torch.reshape(valuek, [-1])
    valuekk = torch.reshape(valuekk, [-1])
    valuesum = torch.reshape(valuesum, [-1])

    Svalue = (valuekk - valuek) / (valuekk * (neibor - 1) - valuesum + torch.tensor(1e-7, dtype=valuek.dtype, device=device))

    # Create an empty tensor of the correct shape
    S = torch.zeros([Xshape[0], Xshape[0]], dtype=Svalue.dtype, device=device)

    # Update S using the index_add_ operation with the correct shape
    idx_rows = idx[:, 0]
    idx_cols = idx[:, 1]
    S[idx_rows, idx_cols] = Svalue

    # Ensure symmetry
    S = (S + S.t()) / 2.0

    return S

def anchor_affinity(X, n_nbrs):
    Dx = squared_distance(X)
    D = -Dx.to(device)
    [Dsort, Didx] = torch.topk(D, n_nbrs + 1, dim=-1)
    # Dsort = Dsort.to(device)
    # Didx = Didx.to(device)
    S = get_S_anchor(Dsort, Didx, n_nbrs)
    return S

def confusion_matrix(y_true, y_pred):


    num_classes = max(y_true.max().item(), y_pred.max().item()) + 1
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    for t, p in zip(y_true.view(-1), y_pred.view(-1)):
        cm[t.long(), p.long()] += 1

    return cm

def cluster_acc(y_true, y_pred):
    y_true = y_true.to(torch.int64)
    y_pred = y_pred.to(torch.int64)
    # print(f'y_true size: {y_true.size()}, y_pred size: {y_pred.size()}')
    assert y_pred.size() == y_true.size()
    w = confusion_matrix(y_true, y_pred).t()
    row_ind, col_ind = linear_assignment(w.max() - w)
    return np.sum([w[row_ind[i], col_ind[i]] for i in range(0,len(row_ind))]) * 1.0 / y_pred.size()


def adjusted_rand_index_torch(y_true, y_pred):
    """
    Compute Adjusted Rand Index (ARI) using PyTorch.
    Args:
        y_true (torch.Tensor): Ground truth labels, shape (n_samples,)
        y_pred (torch.Tensor): Predicted labels, shape (n_samples,)
    Returns:
        float: Adjusted Rand Index score
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()


    assert y_true.shape == y_pred.shape

    n_samples = y_true.shape[0]


    contingency = torch.zeros((y_true.max() + 1, y_pred.max() + 1), device=y_true.device)
    for i in range(n_samples):
        contingency[y_true[i], y_pred[i]] += 1


    sum_rows = contingency.sum(dim=1)
    sum_cols = contingency.sum(dim=0)


    n_c = torch.combinations(contingency.reshape(-1), r=2).sum()
    n_k = torch.combinations(sum_rows, r=2).sum() + torch.combinations(sum_cols, r=2).sum()


    n_t = torch.combinations(torch.tensor([n_samples], device=y_true.device), r=2).sum()


    if n_t == 0:
        return 1.0

    expected_index = n_k / n_t
    max_index = (n_c + n_k) / 2

    if max_index - expected_index == 0:
        return 1.0

    ari = (n_c - expected_index) / (max_index - expected_index)

    return ari.item()

def mkmeans(X, nclusters, niter=100, batch_size=32, device='cpu'):
    """
    Perform KMeans clustering using PyTorch.
    # Arguments:
        X: torch.Tensor, input data of shape (n_samples, n_features)
        nclusters: int, number of clusters
        niter: int, number of iterations
        batch_size: int, size of the mini-batches
        device: str, 'cpu' or 'cuda'
    # Returns:
        y_pred: torch.Tensor, predicted cluster labels of shape (n_samples,)
    """
    # Ensure X is on the correct device
    X = X.to(device)
    n_samples, n_features = X.shape

    # Initialize cluster centers randomly from data points
    indices = torch.randperm(n_samples)[:nclusters]
    centers = X[indices]

    for _ in range(niter):
        # Shuffle the data for mini-batch processing
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            batch_indices = perm[i:i + batch_size]
            batch = X[batch_indices]

            # Compute distances between batch points and cluster centers
            distances = torch.cdist(batch, centers, p=2)  # Euclidean distance

            # Assign each point in the batch to the nearest center
            labels = distances.argmin(dim=1)

            # Update cluster centers
            for k in range(nclusters):
                points_in_cluster = batch[labels == k]
                if points_in_cluster.shape[0] > 0:  # Avoid division by zero
                    centers[k] = points_in_cluster.mean(dim=0)

    # Assign all points to the nearest cluster center
    distances = torch.cdist(X, centers, p=2)
    y_pred = distances.argmin(dim=1)

    return y_pred


def run_dbscan(embeddings, eps=0.5, min_samples=5, pca_dim=None):


    if pca_dim is not None and pca_dim < embeddings.shape[1]:
        pca = PCA(n_components=pca_dim)
        embeddings = pca.fit_transform(embeddings)

    db = DBSCAN(eps=eps, min_samples=min_samples, algorithm='kd_tree', n_jobs=-1)
    labels = db.fit_predict(embeddings)

    return labels


def normalized_mutual_info_score_torch(y_true, y_pred, eps=1e-10):
    """
    Compute Normalized Mutual Information (NMI) using PyTorch.
    Args:
        y_true (torch.Tensor): Ground truth labels, shape (n_samples,)
        y_pred (torch.Tensor): Predicted labels, shape (n_samples,)
        eps (float): Small value to avoid division by zero
    Returns:
        float: Normalized Mutual Information score
    """
    # Ensure inputs are 1D tensors
    y_true = y_true.to(device)
    y_pred = y_pred.to(device)

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    assert y_true.shape == y_pred.shape, "y_true and y_pred must have the same shape"

    # Unique classes and their counts
    unique_y_true, counts_y_true = torch.unique(y_true, return_counts=True)
    unique_y_pred, counts_y_pred = torch.unique(y_pred, return_counts=True)

    # Probabilities of each class
    P_y_true = counts_y_true.float() / len(y_true)
    P_y_pred = counts_y_pred.float() / len(y_pred)

    # Joint probability matrix
    joint_hist = torch.zeros(len(unique_y_true), len(unique_y_pred), device=device)
    for i, cls_true in enumerate(unique_y_true):
        for j, cls_pred in enumerate(unique_y_pred):
            joint_hist[i, j] = torch.sum((y_true == cls_true) & (y_pred == cls_pred)).float()

    P_joint = joint_hist / joint_hist.sum()

    # Marginal probabilities
    P_y_true_marginal = P_joint.sum(dim=1)
    P_y_pred_marginal = P_joint.sum(dim=0)

    # Compute mutual information
    non_zero_mask = P_joint > eps
    P_joint_masked = P_joint[non_zero_mask]
    P_y_true_marginal_masked = P_y_true_marginal.unsqueeze(1).expand_as(P_joint)[non_zero_mask]
    P_y_pred_marginal_masked = P_y_pred_marginal.unsqueeze(0).expand_as(P_joint)[non_zero_mask]

    mutual_info = torch.sum(
        P_joint_masked * torch.log(P_joint_masked / (P_y_true_marginal_masked * P_y_pred_marginal_masked))
    )

    # Compute entropies
    H_y_true = -torch.sum(P_y_true * torch.log(P_y_true + eps))
    H_y_pred = -torch.sum(P_y_pred * torch.log(P_y_pred + eps))

    # Compute NMI
    NMI = 2 * mutual_info / (H_y_true + H_y_pred + eps)

    return NMI.item()

