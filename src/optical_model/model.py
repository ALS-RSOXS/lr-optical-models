"""
Generalized Building Block Optical Model.
"""

from enum import Enum


class OpticalSymmetry(Enum):
    ISOTROPIC = "isotropic"
    UNIAXIAL = "uniaxial"
    BIAXIAL = "biaxial"
    GENERAL = "general"


class OpticalConstant:
    @property
    def symmetry(self) -> OpticalSymmetry: ...
    @property
    def delta(self) -> float: ...
    @property
    def beta(self) -> float: ...
    @property
    def n(self) -> complex: ...
    @property
    def sld(self) -> float: ...


class ResonantFeature: ...
    def __call__(self, *args, **kwargs):
        imag_part = amplitude * np.exp(-1 / 2 * ((energy - resonance) / width) ** 2)
        real_part = amplitude * (2.0 / np.sqrt(np.pi)) * dawsn((energy - resonance) / (np.sqrt(2) * width))
        return real_part + 1j * imag_part

class IonizationStep:
    def __call__(self, *args: Any, **kwds: Any) -> Any:
        ...

class DispersiveOpticalModel:
    def __call__(self, energy_ev: float) -> complex:
        """
        Index of refraction as a function of energy.

        Parameters
        ----------
        energy_ev : float
            _description_

        Returns
        -------
        complex
            _description_
        """
