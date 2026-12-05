"""PCSP CUB ELBO; mixture/conditional shared-prior term follows PolyMNIST m2."""
import torch
from utils import log_mean_exp


def _m_pcsp_elbo(model, data, epoch, test=False):
    if test:
        posteriors, likelihoods, latents = model.self_and_cross_modal_generation_forward(data, K=1)
        nearest = None
    else:
        posteriors, likelihoods, latents, nearest, _ = model(data, K=1)
    qz, qw = [], []
    for vae, posterior in zip(model.vaes, posteriors):
        mean, scale = vae.qu_x_params if hasattr(vae, 'qu_x_params') else (posterior.loc, posterior.scale)
        mu_w, mu_z = mean.split([model.params.latent_dim_w, model.params.latent_dim_z], -1)
        sc_w, sc_z = scale.split([model.params.latent_dim_w, model.params.latent_dim_z], -1)
        qw.append(torch.distributions.Normal(mu_w, sc_w))
        qz.append(torch.distributions.Normal(mu_z, sc_z))
    log_weights = []
    if test:
        standard_weight = 1.0
    else:
        standard_weight = 1.0 - model.prototype_weight(epoch)
    prototype_weight = 0.0 if test else model.prototype_weight(epoch)
    pz_mu, pz_scale = model.standard_shared_prior
    pz_standard = model.pz(pz_mu, pz_scale)
    for source, latent in enumerate(latents):
        w, z = latent.split([model.params.latent_dim_w, model.params.latent_dim_z], -1)
        lpz = pz_standard.log_prob(z).sum(-1)
        lpw = model.pz(*model.vaes[source].standard_private_prior).log_prob(w).sum(-1)
        lqz = log_mean_exp(torch.stack([q.log_prob(z).sum(-1) for q in qz]))
        lqw = qw[source].log_prob(w).sum(-1)
        reconstruction = []
        for target, px in enumerate(likelihoods[source]):
            logp = px.log_prob(data[target]).reshape(*px.batch_shape[:2], -1)
            reconstruction.append((logp * model.vaes[target].llik_scaling).sum(-1))
        lpx = torch.stack(reconstruction).sum(0)
        lp_shared = lpz * standard_weight
        if prototype_weight:
            lp_shared = lp_shared + prototype_weight * model.log_prob_sz(nearest, z)
        log_weights.append(lpx + model.params.beta * (lp_shared + lpw - lqz - lqw))
    weights = torch.stack(log_weights)  # modality x K x batch
    return log_mean_exp(weights, dim=1).mean(0).sum()


def m_pcsp_elbo(model, data, epoch=None, K=1, test=False):
    if K != 1:
        raise ValueError('CUB controlled protocol uses K=1')
    epoch = model._epoch if epoch is None else epoch
    return _m_pcsp_elbo(model, data, epoch, test=test)
