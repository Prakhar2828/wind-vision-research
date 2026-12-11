"""Train-only spectral conditioning for known additive white sensor noise."""
from dataclasses import dataclass
import numpy as np

from windvision.spectral import SpectralPredictor


@dataclass(frozen=True)
class SpectralMoments:
    """Normalized Fourier covariance and means with the historical fixed geometry."""

    predictor: SpectralPredictor
    observed_covariance: np.ndarray
    cross_covariance: np.ndarray

    @classmethod
    def fit(cls, predictor, fields):
        fields = np.asarray(fields)
        if (fields.ndim != 3 or len(fields) < 2 or fields.shape[1:] !=
                (len(predictor.profile), predictor.n_time) or
                np.iscomplexobj(fields) or not np.isfinite(fields).all()):
            raise ValueError("Expected at least two finite full training fields")
        ft = np.fft.rfft((fields.astype(np.float64)-predictor.profile[None,:,None])/49,
                         axis=-1, norm="ortho").transpose(2,0,1)
        mean = ft.mean(axis=1)
        ft -= mean[:,None,:]
        o, m = predictor.observed, predictor.withheld
        xo, xm = ft[:,:,o], ft[:,:,m]
        divisor = len(fields)-1
        oo = np.einsum("fbi,fbj->fij",xo,xo.conj())/divisor
        mo = np.einsum("fbi,fbj->fij",xm,xo.conj())/divisor
        # Use the Hermitian part to remove roundoff asymmetry.
        oo = (oo + oo.swapaxes(-1,-2).conj())/2
        fitted = SpectralPredictor(o,m,predictor.profile,mean[:,o],mean[:,m],
                                   np.zeros_like(mo),predictor.n_time)
        return cls(fitted,oo,mo)

    def solve(self, noise_sd_mps):
        """Return the point predictor and its regularized observed covariance."""
        if not np.isrealobj(noise_sd_mps) or not np.isfinite(noise_sd_mps) or noise_sd_mps < 0:
            raise ValueError("Expected a finite nonnegative observation noise SD")
        c = self.observed_covariance
        ridge = .02*c.diagonal(axis1=1,axis2=2).real.mean(1) + 1e-8
        a = c + (ridge + (noise_sd_mps/49)**2)[:,None,None]*np.eye(c.shape[1])
        transfer = np.linalg.solve(a, self.cross_covariance.swapaxes(-1,-2).conj())
        p = self.predictor
        return SpectralPredictor(p.observed,p.withheld,p.profile,p.mean_obs,p.mean_missing,
                                 transfer.swapaxes(-1,-2).conj(),p.n_time), a


def predicted_noise_rms(transfer, n_time, noise_sd_mps):
    """Aggregate prediction perturbation for iid observation noise in m/s."""
    if (n_time < 4 or n_time % 2 or transfer.ndim != 3
            or transfer.shape[0] != n_time//2+1):
        raise ValueError("Expected an even-time real Fourier transfer")
    energy = (np.abs(transfer[1:-1])**2).sum()*2
    energy += (transfer[[0,-1]].real**2).sum()
    return noise_sd_mps*float(np.sqrt(energy/(n_time*transfer.shape[1])))
