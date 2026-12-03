"""View of the wind-rippled underside of the sea from the diver's camera."""
import numpy as np

from .model import SURFACE_Z


# Wavelength in metres, steepness A*k, heading, starting phase.
MODES = np.array([
    [6.40, .090, 1.58, 1.1], [4.20, .072, 2.35, 3.4],
    [3.10, .140, 1.83, .4], [1.72, .155, 1.91, 2.3],
    [.92, .107, 1.74, .7], [.63, .065, 2.00, 2.1],
    [.41, .036, .84, 1.4], [.29, .024, 2.38, 4.0],
])
K = 2*np.pi/MODES[:, 0]
KX, KY = K*np.cos(MODES[:, 2]), K*np.sin(MODES[:, 2])
OMEGA = np.sqrt(9.81*K)
METRES_PER_LENGTH = 2.58
# Last continuous patch of reflected water on the source image, measured by
# eye at x = 15%, 50%, 85%. A translucent margin makes the boundary about
# 2–3% of the source height wide. The school masks individual points.
EDGE_SAMPLES = np.array([
    # source frame, left / centre / right as fractions of the full image
    [0, .241,.253,.268], [12,.250,.272,.284], [24,.340,.359,.367],
    [36,.380,.392,.380], [48,.367,.382,.378], [60,.399,.420,.414],
    [72,.415,.436,.416], [84,.422,.432,.436], [96,.394,.399,.396],
    [108,.316,.336,.339], [120,.241,.258,.265], [132,.202,.220,.237],
    [144,.148,.169,.195], [156,.143,.159,.170], [168,.202,.222,.236],
    [180,.323,.349,.357], [192,.324,.330,.339], [208,.311,.320,.315],
])


def _measured_edge(time, across):
    # Short, symmetric exposure window keeps the hand readings from giving
    # the visible range a change of velocity exactly at a measured frame.
    clock = 24*time + np.arange(-3, 4)
    window = np.array([1., 2., 3., 4., 3., 2., 1.])/16
    left, middle, right = [window @ np.interp(clock, EDGE_SAMPLES[:,0], col)
                           for col in EDGE_SAMPLES[:,1:].T]
    u = (across-.5)/.35
    return middle + .5*(right-left)*u + .40*(right+left-2*middle)*u*u/(1+.22*u*u)


def _waves(x, y, time, *, elevation=False, footprint=None):
    grad_x, grad_y = np.zeros_like(x), np.zeros_like(y)
    height = np.zeros_like(x)
    for k, kx, ky, omega, (_, steepness, _, phase) in zip(K,KX,KY,OMEGA,MODES):
        argument = kx*x + ky*y - omega*time + phase
        # The pinhole packs more wavelengths into each cell with distance.
        # Integrate unresolved crests into their mean luminance.
        if footprint is not None:
            filt = np.exp(-.5 * (k * footprint)**2)
        elif x.ndim == 2:
            spread_y, spread_x = np.gradient(argument)
            filt = np.exp(-.095 * (spread_y**2 + spread_x**2))
        else:
            filt = np.exp(-.095 * np.gradient(argument)**2)
        amplitude = steepness/k
        if elevation:
            height += amplitude*filt*np.sin(argument)
        else:
            slope = amplitude*filt*np.cos(argument)
            grad_x += kx*slope
            grad_y += ky*slope
    return height if elevation else (grad_x,grad_y)
