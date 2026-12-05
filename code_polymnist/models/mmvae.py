# Base MMVAE class definition
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import get_mean
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment


class MMVAE(nn.Module):
    def __init__(self, device, prior_dist, params, *vaes):
        super(MMVAE, self).__init__()
        self.pu = prior_dist
        self.pz = prior_dist
        self.pw = prior_dist
        self.fc_mu_z = nn.Linear(12544, params.latent_dim_z)
        self.fc_lv_z = nn.Linear(12544, params.latent_dim_z)
        self.vaes = nn.ModuleList([vae(params, self.fc_mu_z, self.fc_lv_z) for vae in vaes])
        self.modelName = None  # filled-in per sub-class
        self.params = params
        self._pu_params = None  # defined in subclass
        self.device = device

    @property
    def pu_params(self):
        return self._pu_params

    def getDataLoaders(batch_size, shuffle=True, device="cuda"):
        # handle merging individual datasets appropriately in sub-class
        raise NotImplementedError

    def forward(self, x, K=1):
        qu_xs, uss = [], []
        out_zs = []
        pseudo_outz = self.get_pseudo_outz()
        distance = 0
        # initialise cross-modal matrix
        px_us = [[None for _ in range(len(self.vaes))] for _ in range(len(self.vaes))]
        for m, vae in enumerate(self.vaes):
            qu_x, px_u, us, out_z = vae(x[m], K=K)
            qu_xs.append(qu_x)
            uss.append(us)
            px_us[m][m] = px_u  # fill-in diagonal
            out_zs.append(out_z)
            
            dot = torch.mm(out_z, pseudo_outz.t())
            distance += dot
        # Convert dot products to squared Euclidean distance (lower = closer)
        pseudo_norm_sq = torch.sum(pseudo_outz ** 2, dim=1)
        distance = len(self.vaes) * pseudo_norm_sq.unsqueeze(0) - 2 * distance
        nearest_neighbor = torch.argmin(distance, dim=1)
        Xz_nn = pseudo_outz[nearest_neighbor]
        # Store out_zs for accumulation (avoid extra forward pass)
        self._current_out_zs = out_zs
            
        for e, us in enumerate(uss):
            for d, vae in enumerate(self.vaes):
                if e != d:  # fill-in off-diagonal
                    _, z_e = torch.split(us, [self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)
                    pw = self.pw(*vae.pw_params)
                    latents_w = pw.rsample(torch.Size([us.size()[0], us.size()[1]])).squeeze(2)
                    if not self.params.no_cuda and torch.cuda.is_available():
                        latents_w.to(self.device)
                    us_combined = torch.cat((latents_w, z_e), dim=-1)
                    px_us[e][d] = vae.px_u(*vae.dec(us_combined))
        return qu_xs, px_us, uss, Xz_nn, out_zs

    def initialize_pseudo_outz(self, out_zs):
        outz_Kmeans = KMeans(n_clusters=self.number_components, random_state=42, n_init=10)
        outz_Kmeans.fit(out_zs.cpu().numpy())
        self.means_z.data = torch.from_numpy(outz_Kmeans.cluster_centers_).float().to(self.device)

    def accumulate_out_zs(self):
        """Accumulate out_zs from the last forward pass for epoch-level update.
        Reuses the out_zs already computed during training to avoid an extra forward pass."""
        if not hasattr(self, '_current_out_zs') or self._current_out_zs is None:
            return
        out_zs = self._current_out_zs
        out_zs_stacked = torch.stack([oz.detach() for oz in out_zs], dim=0)
        out_zs_mean = torch.mean(out_zs_stacked, dim=0)
        self.out_zs_accumulator.append(out_zs_mean.cpu())

    def epoch_end_update_means_z(self, momentum=0.5):
        """Update means_z using KMeans on accumulated out_zs with momentum smoothing.
        This replaces the per-batch online update with a robust epoch-level update
        that avoids the self-reinforcing feedback loop of assignment-based updates."""
        if len(self.out_zs_accumulator) == 0:
            return
        out_zs_all = torch.cat(self.out_zs_accumulator, dim=0)
        self.out_zs_accumulator = []  # clear accumulator

        # Run KMeans on accumulated out_zs
        kmeans = KMeans(n_clusters=self.number_components, random_state=42,
                        init=self.means_z.data.cpu().numpy(), n_init=1)
        kmeans.fit(out_zs_all.numpy())
        new_centers = torch.from_numpy(kmeans.cluster_centers_).float().to(self.device)

        # Match new centers to old centers (handle label permutation)
        matched_new_centers = self._match_centers(self.means_z.data, new_centers)

        # Update means_z with momentum
        self.means_z.data = momentum * self.means_z.data + (1 - momentum) * matched_new_centers

    def _match_centers(self, old_centers, new_centers):
        """Match new KMeans centers to old centers using optimal Hungarian matching.
        This handles the label permutation problem: KMeans labels are arbitrary,
        so cluster 0 in one run may correspond to cluster 5 in another.
        Without matching, the momentum update would mix up different clusters."""
        # Pairwise squared Euclidean distances between old and new centers
        dist = torch.cdist(old_centers, new_centers).pow(2).cpu().numpy()  # (K, K)
        # Hungarian: minimize distance
        _, col_ind = linear_sum_assignment(dist)
        matched = new_centers[col_ind]
        return matched

    def generate(self, N):
        self.eval()
        with torch.no_grad():
            data = []
            indx = torch.randint(0, self.number_components, (N,))
            X = self.get_pseudo_outz()[indx]    
            qz_x_mean, qz_x_lv = self.generate_pzx_params(X)
            latents_z = self.pz(qz_x_mean, qz_x_lv).rsample().view(N, 1, -1)
            for d, vae in enumerate(self.vaes):
                pu = self.pu(*self.pu_params)
                latents_u_to_split = pu.rsample(torch.Size([N]))
                latents_w_new, _ = torch.split(latents_u_to_split, [self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)
                latents = torch.cat((latents_w_new, latents_z), dim=-1)
                px_u = vae.px_u(*vae.dec(latents))
                data.append(px_u.mean.view(-1, *px_u.mean.size()[2:]))
        return data  # list of generations---one for each modality

    def reconstruct_and_cross_reconstruct_forw(self, data):
        qu_xs, uss = [], []
        # initialise cross-modal matrix
        px_us = [[None for _ in range(len(self.vaes))] for _ in range(len(self.vaes))]
        # pw = self.pz(torch.zeros(1, self.params.latent_dim_w), torch.ones(1, self.params.latent_dim_w))
        for m, vae in enumerate(self.vaes):
            qu_x, px_u, us, _ = vae(data[m], K=1)
            qu_xs.append(qu_x)
            uss.append(us)
            px_us[m][m] = px_u  # fill-in diagonal
        for e, us in enumerate(uss):
            latents_w, latents_z = torch.split(us, [self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)
            pu = self.pu(*self.pu_params)
            latents_u_to_split = pu.rsample(torch.Size([us.size()[0], us.size()[1]])).squeeze(2)
            latents_w_new, _ = torch.split(latents_u_to_split, [self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)
            us = torch.cat((latents_w_new, latents_z), dim=-1)
            for d, vae in enumerate(self.vaes):
                if e != d:  # fill-in off-diagonal
                    px_us[e][d] = vae.px_u(*vae.dec(us))
        return qu_xs, px_us, uss

    def reconstruct_and_cross_reconstruct(self, data):
        self.eval()
        with torch.no_grad():
            _, px_us, _ = self.reconstruct_and_cross_reconstruct_forw(data)
            # ------------------------------------------------
            # cross-modal matrix of reconstructions
            recons = [[get_mean(px_u) for px_u in r] for r in px_us]
        return recons
