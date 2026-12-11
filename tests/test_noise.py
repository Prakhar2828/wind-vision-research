"""Numerical checks for normalized noisy conditioning."""
import unittest
import numpy as np

from windvision.noise import SpectralMoments, predicted_noise_rms
from windvision.spectral import SpectralPredictor


class NoiseAwareTests(unittest.TestCase):
    def test_known_moments_and_exact_observation_boundary(self):
        p = SpectralPredictor(np.array([0]),np.array([1]),np.zeros(2),np.zeros((5,1)),
                              np.zeros((5,1)),np.zeros((5,1,1)),8)
        covariance=np.broadcast_to(np.array([[[2.0]]]),(5,1,1))
        cross=np.broadcast_to(np.array([[[1.0]]]),(5,1,1))
        fit=SpectralMoments(p,covariance,cross)
        low,_=fit.solve(0)
        high,_=fit.solve(49)
        np.testing.assert_allclose(high.transfer,1/(2+.04+1e-8+1),rtol=1e-15)
        self.assertLess(np.linalg.norm(high.transfer),np.linalg.norm(low.transfer))
        self.assertAlmostEqual(predicted_noise_rms(high.transfer,8,49),49/(3.04+1e-8))
        self.assertEqual(predicted_noise_rms(low.transfer,8,0),0)
        with self.assertRaises(ValueError):
            fit.solve(-1)

    def test_hermitian_fit_and_scaled_transform(self):
        p = SpectralPredictor(np.array([0]),np.array([1]),np.zeros(2),np.zeros((5,1)),
                              np.zeros((5,1)),np.zeros((5,1,1)),8)
        x=np.random.default_rng(123).standard_normal((21,8))
        fit=SpectralMoments.fit(p,np.stack((49*x,98*x),axis=1))
        spectral,_=fit.solve(0)
        np.testing.assert_allclose(fit.cross_covariance,2*fit.observed_covariance)
        np.testing.assert_allclose(
            fit.observed_covariance[:,0,0],
            np.var(np.fft.rfft(x,norm="ortho"),axis=0,ddof=1),rtol=1e-14)
        np.testing.assert_allclose(spectral.transfer.imag,0,atol=1e-16)
