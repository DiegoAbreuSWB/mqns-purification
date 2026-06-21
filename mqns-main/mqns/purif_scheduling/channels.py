"""
Channel purification models.

Implements Bit-Flip (Eq 3-5), Werner (Eq 6-8), and Mixed channels
from: Tavares, Abreu et al. "Estratégia de Agendamento de Purificação Híbrida..."
"""
import math
import random
from abc import ABC, abstractmethod


class Channel(ABC):
    @abstractmethod
    def p_suc(self, F1: float, F2: float) -> float:
        """Purification success probability for two EPR pairs."""

    @abstractmethod
    def F_out(self, F1: float, F2: float) -> float:
        """Output fidelity on success."""

    def attempt(self, F1: float, F2: float) -> tuple[bool, float]:
        p = self.p_suc(F1, F2)
        if random.random() < p:
            return True, self.F_out(F1, F2)
        return False, F1  # keep first pair on failure


class BitFlipChannel(Channel):
    """
    Bit-flip channel: ρ = F|Φ+><Φ+| + (1-F)|Ψ+><Ψ+|.
    Exact heterogeneous formula (Table 1 generalised).
      p_suc = F1*F2 + (1-F1)*(1-F2)
      F'    = F1*F2 / p_suc
    """

    def p_suc(self, F1: float, F2: float) -> float:
        return F1 * F2 + (1 - F1) * (1 - F2)

    def F_out(self, F1: float, F2: float) -> float:
        p = self.p_suc(F1, F2)
        return F1 * F2 / p if p > 1e-12 else F1


class WernerChannel(Channel):
    """
    Werner channel: ρ = F|Φ+><Φ+| + (1-F)/3·(Ψ+,Φ-,Ψ-).
    Homogeneous formulas (Eq 7, 8) with geometric-mean for heterogeneous inputs.
      p_suc = (F + (1-F)/3)² + (2(1-F)/3)²
      F'    = (F² + (1/9)(1-F)²) / p_suc
    """

    @staticmethod
    def _eff(F1: float, F2: float) -> float:
        return math.sqrt(max(F1, 0.0) * max(F2, 0.0))

    def p_suc(self, F1: float, F2: float) -> float:
        F = self._eff(F1, F2)
        return (F + (1 - F) / 3) ** 2 + (2 * (1 - F) / 3) ** 2

    def F_out(self, F1: float, F2: float) -> float:
        F = self._eff(F1, F2)
        p = self.p_suc(F1, F2)
        return (F ** 2 + (1 / 9) * (1 - F) ** 2) / p if p > 1e-12 else F


class MixedChannel(Channel):
    """
    Mixed channel: alternates bit-flip / Werner randomly at each operation.
    Default: 50/50 probability (parametrisable via p_bitflip).
    """

    def __init__(self, p_bitflip: float = 0.5):
        self.p_bitflip = p_bitflip
        self._bf = BitFlipChannel()
        self._w = WernerChannel()

    def p_suc(self, F1: float, F2: float) -> float:
        return (self.p_bitflip * self._bf.p_suc(F1, F2)
                + (1 - self.p_bitflip) * self._w.p_suc(F1, F2))

    def F_out(self, F1: float, F2: float) -> float:
        return (self.p_bitflip * self._bf.F_out(F1, F2)
                + (1 - self.p_bitflip) * self._w.F_out(F1, F2))

    def attempt(self, F1: float, F2: float) -> tuple[bool, float]:
        if random.random() < self.p_bitflip:
            return self._bf.attempt(F1, F2)
        return self._w.attempt(F1, F2)


CHANNELS: dict[str, Channel] = {
    "bitflip": BitFlipChannel(),
    "werner":  WernerChannel(),
    "mixed":   MixedChannel(),
}
