"""Small local example: condition six freshly synthesized histories on noisy tracks."""
from synthetic import covariances, fit, generate, noisy, m
import numpy as np

cov, _ = covariances()
truth=generate(cov,6,99301)
x=noisy(truth,99301)
pred,spread=fit(cov,np.zeros(cov.shape[:2]),0)(x)
np.testing.assert_equal(pred.shape,(6,15,64))
assert np.isfinite(pred).all() and np.all(spread>0)
print(f"Synthetic example: six fields, 15 withheld tracks; pooled RMSE {np.sqrt(np.mean((truth[:,m]-pred)**2)):.4f} m/s")
